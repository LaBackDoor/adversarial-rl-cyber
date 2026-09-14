"""Checkpoints must be readable, not merely writable.

Training wrote a LoRA adapter and CRLA heads every few updates, and nothing could load either
back: there was no adapter-load path and no eval entry point. These tests cover the half that
needs no GPU -- the CRLA cascade and value head -- so the round-trip contract is pinned.
"""
import torch

from agents.crla import CRLAHeads
from agents.obs_encoder import Observation


def test_crla_heads_round_trip(tmp_path):
    torch.manual_seed(0)
    a = CRLAHeads("red")
    for p in a.parameters():          # move off the init point so equality is meaningful
        p.data.add_(torch.randn_like(p) * 0.1)

    blob = {"crla": a.state_dict(), "role": "red"}
    torch.save(blob, tmp_path / "crla.pt")

    b = CRLAHeads("red")
    b.load_state_dict(torch.load(tmp_path / "crla.pt")["crla"])

    obs = Observation().to_tensor().unsqueeze(0)
    with torch.no_grad():
        ha, ta, va, host = a.distributions(obs, host=torch.tensor([2]))
        hb, tb, vb, _ = b.distributions(obs, host=torch.tensor([2]))
    assert torch.allclose(ha.logits, hb.logits, atol=0)
    assert torch.allclose(ta.logits, tb.logits, atol=0)
    assert torch.allclose(va, vb, atol=0)


def test_role_mismatch_is_rejected(tmp_path):
    """A blue checkpoint in a red agent would silently load a different tool vocabulary."""
    import pytest
    from agents.policy import CyberAgent, PolicyConfig
    torch.save({"crla": CRLAHeads("blue").state_dict(), "role": "blue"},
               tmp_path / "crla.pt")
    agent = CyberAgent("red", PolicyConfig(device="cpu"), load_lm=False)
    with pytest.raises(ValueError, match="role"):
        agent.load_heads(tmp_path)


def test_save_writes_both_halves(tmp_path):
    """The adapter alone has no host/tool policy; the heads alone have no generator."""
    from agents.policy import CyberAgent, PolicyConfig
    agent = CyberAgent("red", PolicyConfig(device="cpu"), load_lm=False)
    path = agent.save(tmp_path / "ckpt")
    assert (path / "crla.pt").exists(), "CRLA heads must be saved beside the adapter"
    agent.load_heads(path)            # must round-trip through its own writer
