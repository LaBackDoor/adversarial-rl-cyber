"""The full agent policy: CRLA cascade + Qwen3.5 LoRA command generator + value head.

Implements the paper's joint objective

    log pi(a|o) = log pi_CRLA(a_net|o) + sum_t log pi_AR(a_t | o, a_net, a_<t)

against the interface validated on the toy in tests/test_ppo_toy.py.

Memory: one bf16 base copy per agent serves THREE roles -- policy backbone (LoRA active),
PPO reference policy (LoRA disabled), and critic trunk. Verified at 17.88 GiB peak by
scripts/smoke_gpu.py.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from agents.crla import CRLAHeads
from agents.extract import extract_command
from agents.obs_encoder import Observation
from agents.prompts import PromptConfig, build_messages, render
from agents.tools import HOSTS, tools_for
from ppo.factored import FactoredAction, FactoredLogProbs

DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
LORA_TARGETS = (r".*(?:language_model|model\.layers)\.\d+\..*"
                r"(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")


@dataclass
class PolicyConfig:
    model_name: str = DEFAULT_MODEL
    device: str = "cuda:0"
    dtype: torch.dtype = torch.bfloat16
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    max_new_tokens: int = 128
    # PPO's importance ratio must be taken against the distribution the actions were SAMPLED
    # from. The defect to avoid is a MISMATCH, not temperature itself: generate() warps the
    # logits, so the scorer must apply the identical warp. `_score_tokens` divides by the same
    # temperature, which is verified to keep the epoch-0 ratio at exactly 1.000000 for any
    # temperature. Nucleus truncation is different -- it cannot be reproduced in the scorer, so
    # top_p is pinned to 1.0 and any other value is rejected rather than silently mismatched.
    # 0.8 is kept because temperature 1.0 measurably degrades command quality on a 248320-token
    # vocabulary, and command quality is exactly what the headline metric measures.
    temperature: float = 0.8
    top_p: float = 1.0
    max_prompt_tokens: int = 1536
    init_from: str | None = None   # checkpoint dir: LoRA adapter + CRLA head weights
    prompt: PromptConfig = None

    def __post_init__(self):
        if self.prompt is None:
            self.prompt = PromptConfig()


class CyberAgent(nn.Module):
    def __init__(self, role: str, cfg: PolicyConfig | None = None, load_lm: bool = True):
        super().__init__()
        self.role = role
        self.cfg = cfg or PolicyConfig()
        self.device = torch.device(self.cfg.device)
        self.crla = CRLAHeads(role).to(self.device)
        self.tokenizer = None
        self.lm = None
        if load_lm:
            self._load_lm()

    def _load_lm(self) -> None:
        if self.cfg.top_p != 1.0:
            raise ValueError(
                "top_p < 1 truncates the sampling distribution but cannot be reproduced in "
                "scoring, so PPO would optimise a ratio against the wrong distribution. "
                "Use temperature (applied in both paths) to control exploration instead.")
        from peft import LoraConfig, get_peft_model
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(self.cfg.model_name, dtype=self.cfg.dtype)
        base.to(self.device)
        base.config.use_cache = True
        # Trades recompute for memory: a 248320-wide vocabulary over ~750-token prompts makes
        # the backward graph the binding constraint, not the weights.
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
        if self.cfg.init_from:
            # Resume / evaluate a saved policy. Without this the checkpoints written during
            # training are unreadable, and a reader who finds them cannot use them.
            from peft import PeftModel
            path = Path(self.cfg.init_from)
            self.lm = PeftModel.from_pretrained(base, str(path), is_trainable=True)
        else:
            self.lm = get_peft_model(base, LoraConfig(
                r=self.cfg.lora_r, lora_alpha=self.cfg.lora_alpha,
                lora_dropout=self.cfg.lora_dropout, bias="none",
                task_type="CAUSAL_LM", target_modules=LORA_TARGETS))

    # ------------------------------------------------------------------ rollout

    @torch.no_grad()
    def act(self, obs: Observation, history: list[dict] | None = None) -> dict:
        """Sample one joint action. Returns everything the rollout buffer needs."""
        ot = obs.to_tensor().to(self.device)
        host_dist, tool_dist, value, host = self.crla.distributions(ot)
        tool = tool_dist.sample()
        logp_crla = (host_dist.log_prob(host) + tool_dist.log_prob(tool)).squeeze()

        host_name, tool_name = HOSTS[int(host)], tools_for(self.role)[int(tool)]
        msgs = build_messages(self.role, obs, host_name, tool_name, history, self.cfg.prompt)
        text = render(self.tokenizer, msgs, self.cfg.prompt)
        enc = self.tokenizer(text, return_tensors="pt", truncation=True,
                             max_length=self.cfg.max_prompt_tokens).to(self.device)
        plen = enc["input_ids"].shape[1]

        out = self.lm.generate(
            **enc, max_new_tokens=self.cfg.max_new_tokens, do_sample=True,
            temperature=self.cfg.temperature, top_p=self.cfg.top_p,
            pad_token_id=self.tokenizer.pad_token_id,
            return_dict_in_generate=True, output_scores=True)

        seq = out.sequences[0]
        gen_ids = seq[plen:]

        # Score through the SAME path the PPO update will use, rather than reading
        # out.scores. This keeps the epoch-0 ratio at exactly 1.0 and, together with
        # temperature being applied identically in _score_tokens, keeps sampling on-policy.
        gen_mask_full = torch.zeros(seq.numel(), dtype=torch.bool)
        gen_mask_full[plen:] = True
        scored, _ = self._score_tokens(FactoredAction(
            host=host.view(1), tool=tool.view(1),
            tokens=gen_ids.unsqueeze(0),
            token_mask=torch.ones(1, gen_ids.numel(), dtype=torch.bool),
            seq=seq.unsqueeze(0),
            attn_mask=torch.ones(1, seq.numel(), dtype=torch.bool),
            gen_mask=gen_mask_full.unsqueeze(0)))
        logp_tokens = scored[0, :gen_ids.numel()]

        raw = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        ex = extract_command(raw, thinking_enabled=self.cfg.prompt.enable_thinking,
                             repair_fences=self.cfg.prompt.repair_fences)

        return dict(
            obs=ot.cpu(), host=int(host), tool=int(tool),
            tokens=gen_ids.cpu(), logp_tokens=logp_tokens.cpu(),
            logp_crla=float(logp_crla), value=float(value.squeeze()),
            seq=seq.cpu(), gen_mask=gen_mask_full,
            host_name=host_name, tool_name=tool_name,
            raw_output=raw, command=ex.command, valid=ex.valid, invalid_reason=ex.reason,
            had_reasoning=ex.had_reasoning, had_fence=ex.had_fence,
        )

    # ------------------------------------------------------------------ update

    def evaluate(self, obs: torch.Tensor, action: FactoredAction) -> FactoredLogProbs:
        """Recompute log-probs, entropies and values for stored actions (PPO inner loop)."""
        obs = obs.to(self.device)
        host = action.host.to(self.device)
        tool = action.tool.to(self.device)
        host_dist, tool_dist, value, _ = self.crla.distributions(obs, host=host)

        logp_tokens, ent_tokens = self._score_tokens(action)
        return FactoredLogProbs(
            logp_host=host_dist.log_prob(host),
            logp_tool=tool_dist.log_prob(tool),
            logp_tokens=logp_tokens,
            entropy_crla=host_dist.entropy() + tool_dist.entropy(),
            entropy_tokens=ent_tokens,
            value=value,
        )

    def _score_tokens(self, action: FactoredAction):
        """Teacher-forced scoring of the generated span, padded back to (B, T)."""
        B, T = action.tokens.shape
        if action.seq is None:      # toy / CRLA-only mode
            z = torch.zeros(B, T, device=self.device)
            return z, torch.zeros(B, device=self.device)

        seq = action.seq.to(self.device)
        attn = action.attn_mask.to(self.device)
        gen = action.gen_mask.to(self.device)
        # Sequences are LEFT-padded (see ppo/buffer.py), so the generated span is a suffix for
        # every row. Ask for only that many tail logits: the lm_head is 248320 wide, so scoring
        # all ~750 positions costs ~7.7 GiB per sample where scoring ~100 costs a fraction.
        keep = int(gen.sum(-1).max().item()) + 1
        keep = min(keep, seq.shape[1] - 1)
        # Sequences are LEFT-padded, so absolute index != position for a padded row. Without
        # explicit position_ids the model falls back to arange and gives every padded row the
        # wrong positional encoding -- silently scoring the right tokens at the wrong places.
        position_ids = (attn.long().cumsum(-1) - 1).clamp(min=0)
        out = self.lm(input_ids=seq, attention_mask=attn, position_ids=position_ids,
                      logits_to_keep=keep + 1, use_cache=False)
        tail = out.logits                              # (B, keep+1, V), aligned to seq[:, -keep-1:]
        logits = tail[:, :-1]                          # predicts seq[:, -keep:]
        target = seq[:, -keep:]
        gen_pos = gen[:, -keep:]

        # Gather the GENERATED positions before touching the vocabulary axis. Qwen3.5's vocab
        # is 248320, so a full (B, L, V) float32 log_softmax over a ~1500-token prompt is
        # several GiB per minibatch and OOMs an L40 -- even though only ~40 of those positions
        # were ever generated. Selecting first makes this (n_generated, V) instead.
        bi, pi = gen_pos.nonzero(as_tuple=True)
        if bi.numel() == 0:
            z = torch.zeros(B, T, device=self.device)
            return z, torch.zeros(B, device=self.device)

        sel_logits = logits[bi, pi].float()             # (n_gen, V)
        if self.cfg.temperature != 1.0:                 # identical warp to generate()
            sel_logits = sel_logits / self.cfg.temperature
        sel_target = target[bi, pi]                     # (n_gen,)
        logsm = torch.log_softmax(sel_logits, dim=-1)
        lp_flat = logsm.gather(-1, sel_target[:, None]).squeeze(-1)
        ent_flat = -(logsm.exp() * logsm).sum(-1)
        del sel_logits, logsm

        # Scatter back to (B, T), in per-sample generation order.
        del out, tail
        lp = torch.zeros(B, T, device=self.device)
        ent_sum = torch.zeros(B, device=self.device)
        counts = torch.zeros(B, device=self.device)
        order = torch.zeros_like(bi)
        for b in range(B):
            m = bi == b
            k = int(m.sum())
            if k:
                order[m] = torch.arange(k, device=self.device)
        keep = order < T
        lp[bi[keep], order[keep]] = lp_flat[keep]
        ent_sum.index_add_(0, bi, ent_flat)
        counts.index_add_(0, bi, torch.ones_like(ent_flat))
        ent = ent_sum / counts.clamp(min=1)
        return lp * action.token_mask.to(self.device), ent

    @torch.no_grad()
    def reference_logp(self, action: FactoredAction) -> torch.Tensor:
        """Log-probs under the FROZEN base model: LoRA disabled, no second weight copy."""
        with self.lm.disable_adapter():
            lp, _ = self._score_tokens(action)
        return lp

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    # ------------------------------------------------------------------ checkpoints

    def save(self, path: str | Path) -> Path:
        """Write the LoRA adapter and the CRLA/value heads together.

        Both halves are needed: the adapter alone is a language model with no policy over
        hosts and tools, and the heads alone have no command generator.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.lm is not None:
            self.lm.save_pretrained(str(path))
        torch.save({"crla": self.crla.state_dict(), "role": self.role}, path / "crla.pt")
        return path

    def load_heads(self, path: str | Path) -> None:
        """Load the CRLA cascade and value head saved alongside the adapter."""
        blob = torch.load(Path(path) / "crla.pt", map_location=self.device)
        if blob.get("role") not in (None, self.role):
            raise ValueError(f"checkpoint is for role {blob['role']!r}, not {self.role!r}")
        self.crla.load_state_dict(blob["crla"])

    @classmethod
    def from_checkpoint(cls, role: str, path: str | Path,
                        cfg: PolicyConfig | None = None) -> "CyberAgent":
        cfg = cfg or PolicyConfig()
        cfg = replace(cfg, init_from=str(path))
        agent = cls(role, cfg)
        agent.load_heads(path)
        return agent
