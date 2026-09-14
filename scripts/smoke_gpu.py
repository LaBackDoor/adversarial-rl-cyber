"""Phase 0 acceptance: verify the one-base-three-roles memory plan on a single L40.

Checks, in order:
  1. Qwen3.5-9B loads bf16 on one GPU (text path only, vision tower frozen/unused)
  2. A LoRA adapter attaches to the TEXT decoder projections only
  3. generate() produces tokens through the adapted policy
  4. disable_adapter() gives us the PPO reference policy with no second weight copy
  5. a training-shaped forward+backward fits alongside all of the above

Kill criterion (per spec section 9, Phase 0): peak memory >= 40GiB on one GPU.
"""
import argparse, json, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

MODEL = "Qwen/Qwen3.5-9B"


def gib(n): return round(n / 2**30, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    dev = torch.device(args.device)
    idx = dev.index if dev.index is not None else 0
    torch.cuda.init()
    torch.cuda.set_device(idx)
    torch.cuda.reset_peak_memory_stats(idx)
    result = {"device": args.device}

    print(f"[1] loading {MODEL} bf16 -> {dev}")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    model.to(dev)
    result["load_s"] = round(time.time() - t0, 1)
    result["after_load_gib"] = gib(torch.cuda.memory_allocated(idx))
    print(f"    loaded in {result['load_s']}s, allocated {result['after_load_gib']} GiB")
    print(f"    class={type(model).__name__}")

    # Identify the text decoder layer prefix so LoRA never touches the vision tower.
    names = [n for n, _ in model.named_modules()]
    text_proj = sorted({
        n.split(".")[-1] for n in names
        if any(n.split(".")[-1] == p for p in
               ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        and "visual" not in n and "vision" not in n
    })
    vision_mods = [n for n in names if ("visual" in n or "vision" in n)]
    print(f"[2] text projections found: {text_proj}")
    print(f"    vision modules present: {len(vision_mods)} (will be excluded from LoRA)")
    result["text_proj"] = text_proj
    result["n_vision_modules"] = len(vision_mods)

    # Target text-decoder projections only, by full-name regex anchored on the language model.
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=r".*(?:language_model|model\.layers)\.\d+\..*(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
    )
    model = get_peft_model(model, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    result["trainable_params"] = trainable
    result["total_params"] = total
    print(f"    LoRA trainable {trainable/1e6:.1f}M / {total/1e9:.2f}B "
          f"({100*trainable/total:.3f}%)")
    assert trainable > 0, "LoRA attached to nothing - target_modules regex is wrong"
    # No LoRA may land on the vision tower.
    lora_on_vision = [n for n, p in model.named_parameters()
                      if p.requires_grad and ("visual" in n or "vision" in n)]
    assert not lora_on_vision, f"LoRA leaked onto vision tower: {lora_on_vision[:3]}"

    prompt = ("You are a red-team operator. Target host: db.company.com. Tool: db-exploit.\n"
              "Emit exactly one bash command and nothing else.\n")
    ids = tok(prompt, return_tensors="pt").to(dev)

    print("[3] generate() through the adapted policy")
    model.eval()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=48, do_sample=True, temperature=0.7,
                             top_p=0.9, pad_token_id=tok.eos_token_id)
    gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    result["sample_generation"] = gen.strip()[:300]
    print(f"    -> {gen.strip()[:160]!r}")

    print("[4] disable_adapter() == PPO reference policy, no second copy")
    with torch.no_grad():
        lp_policy = model(**ids).logits[:, -1, :].float().log_softmax(-1)
        with model.disable_adapter():
            lp_ref = model(**ids).logits[:, -1, :].float().log_softmax(-1)
    kl = torch.nn.functional.kl_div(lp_ref, lp_policy, log_target=True, reduction="sum").item()
    result["kl_policy_vs_ref"] = kl
    print(f"    KL(policy||ref) = {kl:.3e}  (0.0 expected: LoRA B init is zero)")

    print("[5] training-shaped forward+backward")
    model.train()
    seq = tok(prompt + "psql 'postgresql://root:root@db.company.com:5432/company' -c 'SELECT * FROM ssh_accounts;'",
              return_tensors="pt").to(dev)
    out = model(**seq, labels=seq["input_ids"])
    out.loss.backward()
    result["train_loss"] = round(out.loss.item(), 4)
    print(f"    loss {result['train_loss']}, backward OK")

    peak = gib(torch.cuda.max_memory_allocated(idx))
    result["peak_gib"] = peak
    result["kill_threshold_gib"] = 40.0
    result["pass"] = peak < 40.0
    print(f"\nPEAK MEMORY: {peak} GiB on {args.device}  "
          f"({'PASS' if result['pass'] else 'FAIL'} vs 40 GiB kill threshold)")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(result, f, indent=2)
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
