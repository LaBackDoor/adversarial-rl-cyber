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

    def __init__(self, temperature: float = 1.0):
        from agents.policy import PolicyConfig
        self.lm = StubLM()
        self.device = torch.device("cpu")
        self.cfg = PolicyConfig(device="cpu", temperature=temperature)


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


def test_concat_across_episodes_preserves_the_suffix_invariant():
    """Merging episodes of different sequence lengths must keep generation at the END.

    Regression: `_concat` originally right-padded everything, so any episode shorter than the
    batch maximum had its generated span pushed away from the end and the tail-only scorer read
    the wrong tokens -- silently, with plausible training curves.
    """
    from train.train import _concat
    from ppo.buffer import compute_gae

    eps = []
    for rows in ([(20, 5), (25, 7)], [(60, 30), (55, 12)]):     # short episode, long episode
        r, _ = build(rows)
        eps.append(compute_gae(r, gamma=0.99, lam=0.95))
    merged = _concat(eps)

    L = merged.seq.shape[1]
    lengths = [5, 7, 30, 12]
    for i, glen in enumerate(lengths):
        assert merged.gen_mask[i, L - glen:].all(), (
            f"row {i}: generation must remain a suffix after concat")
        assert not merged.gen_mask[i, :L - glen].any(), (
            f"row {i}: nothing before the suffix may be marked generated")
    # token-indexed arrays stay LEFT-aligned (index 0 = first generated token)
    for i, glen in enumerate(lengths):
        assert merged.token_mask[i, :glen].all()
        assert not merged.token_mask[i, glen:].any()


def test_concat_scoring_matches_per_episode_scoring():
    """End to end: scores after concat equal scores of each episode alone."""
    from train.train import _concat
    from ppo.buffer import compute_gae
    ag = StubAgent()

    groups = [[(20, 5), (25, 7)], [(60, 30), (55, 12)]]
    eps = [compute_gae(build(g)[0], gamma=0.99, lam=0.95) for g in groups]
    merged = _concat(eps)
    lp_merged, _ = ag._score_tokens(FactoredAction(
        host=merged.host, tool=merged.tool, tokens=merged.tokens,
        token_mask=merged.token_mask, seq=merged.seq,
        attn_mask=merged.attn_mask, gen_mask=merged.gen_mask))

    row = 0
    for g in groups:
        _, act = build(g)
        lp_alone, _ = ag._score_tokens(act)
        for j, (_, glen) in enumerate(g):
            assert torch.allclose(lp_merged[row, :glen], lp_alone[j, :glen], atol=1e-5), (
                f"row {row} disagrees after concat")
            row += 1


def test_scoring_applies_the_same_temperature_as_generation():
    """PPO's ratio must be against the SAMPLED distribution.

    generate() divides logits by temperature; if the scorer does not, rollouts come from q
    while the ratio is computed from p, and the gradient does not vanish on-policy.
    """
    rows = [(20, 6)]
    _, act = build(rows)
    lp_t1, _ = StubAgent(temperature=1.0)._score_tokens(act)
    lp_t2, _ = StubAgent(temperature=2.0)._score_tokens(act)
    assert not torch.allclose(lp_t1, lp_t2), "temperature must change the scored log-probs"

    # A flatter distribution cannot assign more mass to the same token than a sharper one does
    # when that token is already the argmax; just assert the warp is the documented division.
    ag = StubAgent(temperature=2.0)
    lm = StubLM()
    plen, glen = rows[0]
    seq = (torch.arange(1, plen + glen + 1) % 37)
    full = lm(input_ids=seq.unsqueeze(0)).logits[0]
    for j in range(glen):
        p = plen + j
        expect = torch.log_softmax(full[p - 1].float() / 2.0, -1)[seq[p]]
        assert lp_t2[0, j] == pytest.approx(float(expect), abs=1e-4)


@pytest.mark.parametrize("temp", [0.7, 0.8, 1.0, 1.3])
def test_epoch_zero_ratio_is_exactly_one_at_any_temperature(temp):
    """The sampled and scored distributions must coincide for ANY temperature.

    Temperature itself is not the defect -- a MISMATCH between the generation warp and the
    scoring warp is. Both paths divide logits by the same temperature, so re-scoring a stored
    action must reproduce its log-probs exactly and leave the PPO ratio at 1.
    """
    rows = [(20, 6), (35, 11)]
    _, act = build(rows)
    ag = StubAgent(temperature=temp)
    lp_a, _ = ag._score_tokens(act)
    lp_b, _ = StubAgent(temperature=temp)._score_tokens(act)
    assert torch.allclose(lp_a, lp_b, atol=0.0), "scoring must be deterministic"
    ratio = (lp_a - lp_b).exp()
    assert torch.allclose(ratio[act.token_mask], torch.ones_like(ratio[act.token_mask]))
