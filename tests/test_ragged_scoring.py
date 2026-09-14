"""Ragged generation lengths under LEFT padding with tail-only logit scoring.

The scorer asks the model for only `max_gen_len + 1` tail logits (the vocabulary is 248320, so
scoring the whole prompt is prohibitive) and relies on the generated span being a SUFFIX of
every row. With ragged lengths -- one row generating 5 tokens, another 40 -- the per-row
alignment and the scatter-back into (B, T) are easy to get subtly wrong, and a misalignment
would silently score the WRONG tokens while still producing plausible training curves.

These tests use a tiny stub LM so they run without a GPU or the 19GB checkpoint.
"""
import pytest
import torch

from ppo.buffer import RolloutBuffer
from ppo.factored import FactoredAction


class StubLM:
    """Deterministic 'logits': position p, token t -> a unique reproducible score."""

    class Out:
        def __init__(self, logits): self.logits = logits

    def __init__(self, vocab=37): self.vocab = vocab

    def __call__(self, input_ids=None, attention_mask=None, position_ids=None,
                 logits_to_keep=None, use_cache=False):
        B, L = input_ids.shape
        if position_ids is None:                      # what a model does without them
            position_ids = torch.arange(L).expand(B, L)
        pos = position_ids.float().unsqueeze(-1)      # (B, L, 1)
        tok = torch.arange(self.vocab).view(1, 1, self.vocab).float()
        logits = torch.sin(pos * 0.7 + tok * 0.31) * 3.0
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:]
        return self.Out(logits)


class StubAgent:
    """Only the pieces _score_tokens touches."""
    from agents.policy import CyberAgent
    _score_tokens = CyberAgent._score_tokens

    def __init__(self):
        self.lm = StubLM()
        self.device = torch.device("cpu")


def build(rows, pad=0):
    """rows: list of (prompt_len, gen_len). Returns a left-padded FactoredAction."""
    buf = RolloutBuffer()
    for plen, glen in rows:
        seq = torch.arange(1, plen + glen + 1) % 37
        gm = torch.zeros(plen + glen, dtype=torch.bool)
        gm[plen:] = True
        buf.add(obs=torch.zeros(3), host=0, tool=0,
                tokens=seq[plen:], logp_tokens=torch.zeros(glen),
                logp_crla=-1.0, value=0.0, reward=0.0, done=1.0,
                seq=seq, gen_mask=gm)
    r = buf.build(pad_token=pad)
    return r, FactoredAction(host=r.host, tool=r.tool, tokens=r.tokens,
                             token_mask=r.token_mask, seq=r.seq,
                             attn_mask=r.attn_mask, gen_mask=r.gen_mask)


def test_left_padding_makes_generation_a_true_suffix():
    r, _ = build([(20, 5), (50, 40), (33, 12)])
    L = r.seq.shape[1]
    for i, glen in enumerate((5, 40, 12)):
        assert r.gen_mask[i, L - glen:].all(), "generated span must reach the end of the row"
        assert not r.gen_mask[i, :L - glen].any(), "nothing before it may be marked generated"


def test_ragged_batch_matches_one_at_a_time():
    """The decisive check: batched ragged scoring == scoring each row alone."""
    ag = StubAgent()
    rows = [(20, 5), (50, 40), (33, 12)]
    r_b, act_b = build(rows)
    lp_batch, _ = ag._score_tokens(act_b)

    for i, row in enumerate(rows):
        r_s, act_s = build([row])
        lp_single, _ = ag._score_tokens(act_s)
        n = row[1]
        assert torch.allclose(lp_batch[i, :n], lp_single[0, :n], atol=1e-5), (
            f"row {i} (gen={n}) disagrees between batched and single scoring")


def test_scores_the_actual_generated_tokens():
    """Guards against an off-by-one that would score neighbouring tokens instead."""
    ag = StubAgent()
    rows = [(15, 6), (40, 25)]
    _, act = build(rows)
    lp, _ = ag._score_tokens(act)

    lm = StubLM()
    for i, (plen, glen) in enumerate(rows):
        seq = (torch.arange(1, plen + glen + 1) % 37)
        full = lm(input_ids=seq.unsqueeze(0)).logits[0]      # (L, V)
        for j in range(glen):
            p = plen + j                                      # absolute position of token j
            expect = torch.log_softmax(full[p - 1].float(), -1)[seq[p]]
            assert lp[i, j] == pytest.approx(float(expect), abs=1e-4), (
                f"row {i} token {j}: scored the wrong position")


def test_padding_contributes_no_logprob_mass():
    ag = StubAgent()
    _, act = build([(20, 3), (60, 30)])
    lp, _ = ag._score_tokens(act)
    assert lp[0, 3:].abs().sum() == 0.0, "short row must be zero beyond its generated length"


def test_entropy_is_per_row_mean_not_contaminated_by_other_rows():
    ag = StubAgent()
    rows = [(20, 5), (50, 40)]
    _, act_b = build(rows)
    _, ent_b = ag._score_tokens(act_b)
    for i, row in enumerate(rows):
        _, act_s = build([row])
        _, ent_s = ag._score_tokens(act_s)
        assert ent_b[i] == pytest.approx(float(ent_s[0]), abs=1e-4)
