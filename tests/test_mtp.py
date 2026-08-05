"""
Tests for multi-token prediction (MTP) training variants (see dev/mtp_single_softmax_proposal.md).

Run: python -m pytest tests/test_mtp.py -v
"""
import torch
import torch.nn.functional as F
import pytest

from nanochat.gpt import GPT, GPTConfig, rotate_features


# -----------------------------------------------------------------------------
# Pure loss-property tests (no model needed)

def test_weighted_ce_prefers_correct_order():
    """
    Variant A's core property: with w1 > w2, the weighted CE strictly prefers
    p(y1) > p(y2) over the swapped assignment. Uses the (new, york) example:
    [0.5, 0.4, 0.1] must score better than [0.4, 0.5, 0.1] for targets (0, 1).
    """
    w1, w2 = 1.0, 0.5
    y1, y2 = 0, 1
    correct = torch.tensor([0.5, 0.4, 0.1]).log()
    swapped = torch.tensor([0.4, 0.5, 0.1]).log()

    def loss(logp):
        return -w1 * logp[y1] - w2 * logp[y2]

    assert loss(correct) < loss(swapped)


def test_rotate_features_preserves_norm():
    """The MTP readout rotation must be an isometry (norm-preserving)."""
    d = 64
    half = d // 2
    theta = (torch.pi / 2) * (0.01 ** (torch.arange(half, dtype=torch.float32) / (half - 1)))
    cos, sin = theta.cos(), theta.sin()
    x = torch.randn(2, 8, d)
    y = rotate_features(x, cos, sin)
    assert y.shape == x.shape
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)
    assert not torch.allclose(x, y)  # and it actually rotates


# -----------------------------------------------------------------------------
# Tiny model tests (CPU, fp32)

@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    config = GPTConfig(sequence_len=64, vocab_size=128, n_layer=2, n_head=2, n_kv_head=2, n_embd=64)
    model = GPT(config)
    model.init_weights()
    model.eval()
    return model


@pytest.fixture(scope="module")
def batch(tiny_model):
    torch.manual_seed(1)
    B, T = 2, 32
    x = torch.randint(0, tiny_model.config.vocab_size, (B, T))
    y = torch.randint(0, tiny_model.config.vocab_size, (B, T))
    return x, y


def test_mtp_none_unchanged(tiny_model, batch):
    """mtp=None must be exactly the original forward (scalar loss / plain logits)."""
    x, y = batch
    loss = tiny_model(x, y)
    assert loss.ndim == 0 and torch.isfinite(loss)
    logits = tiny_model(x)
    assert logits.shape == (*x.shape, tiny_model.config.vocab_size)


def test_wce_zero_weight_equals_baseline(tiny_model, batch):
    """Variant A with weight 0 must reproduce the baseline loss exactly."""
    x, y = batch
    baseline = tiny_model(x, y)
    total, ntp, mtp = tiny_model(x, y, mtp=('wce', 0.0))
    assert torch.allclose(total, baseline)
    assert torch.allclose(ntp, baseline)
    assert torch.isfinite(mtp)


@pytest.mark.parametrize("variant", ["wce", "rot"])
def test_mtp_loss_decomposition(tiny_model, batch, variant):
    """total = ntp + weight * mtp, all finite, for both variants."""
    x, y = batch
    weight = 0.3
    total, ntp, mtp = tiny_model(x, y, mtp=(variant, weight))
    assert all(torch.isfinite(t) for t in (total, ntp, mtp))
    assert torch.allclose(total, ntp + weight * mtp, atol=1e-6)


@pytest.mark.parametrize("variant", ["wce", "rot"])
def test_mtp_loss_matches_manual_shifted_ce(tiny_model, batch, variant):
    """The t+2 loss must be CE of the second-frame logits against targets shifted left by one."""
    x, y = batch
    _, _, mtp_loss = tiny_model(x, y, mtp=(variant, 1.0))
    logits1, logits2 = tiny_model(x, mtp=(variant, 0.0))
    y2 = torch.cat([y[:, 1:], y.new_full((y.size(0), 1), -1)], dim=1)
    manual = F.cross_entropy(logits2.reshape(-1, logits2.size(-1)), y2.reshape(-1), ignore_index=-1)
    assert torch.allclose(mtp_loss, manual, atol=1e-5)


def test_inference_frames(tiny_model, batch):
    """'wce' reads both predictions from one distribution; 'rot' produces a distinct second frame."""
    x, _ = batch
    l1, l2 = tiny_model(x, mtp=('wce', 0.0))
    assert l1 is l2  # same tensor: top-1 -> t+1, top-2 -> t+2
    r1, r2 = tiny_model(x, mtp=('rot', 0.0))
    assert r1.shape == r2.shape == (*x.shape, tiny_model.config.vocab_size)
    assert not torch.allclose(r1, r2)  # separate distributions
    assert torch.allclose(r1, tiny_model(x))  # frame 1 is the ordinary readout, untouched


@pytest.mark.parametrize("variant", ["wce", "rot"])
def test_mtp_backward(tiny_model, batch, variant):
    """Gradients flow through the MTP loss to the trunk and lm_head."""
    x, y = batch
    tiny_model.zero_grad(set_to_none=True)
    total, _, _ = tiny_model(x, y, mtp=(variant, 0.3))
    total.backward()
    assert tiny_model.lm_head.weight.grad is not None
    assert torch.isfinite(tiny_model.lm_head.weight.grad).all()
    assert tiny_model.transformer.wte.weight.grad is not None
    tiny_model.zero_grad(set_to_none=True)


def test_state_dict_unchanged(tiny_model):
    """MTP adds no parameters and no persistent buffers: checkpoint format is unchanged."""
    keys = set(tiny_model.state_dict().keys())
    assert not any('mtp' in k for k in keys)


def test_evaluate_mtp_metrics(tiny_model, batch):
    """evaluate_mtp returns sane rates for both variants."""
    from nanochat.loss_eval import evaluate_mtp
    x, y = batch

    def batches():
        while True:
            yield x, y

    for variant in ("wce", "rot"):
        metrics = evaluate_mtp(tiny_model, batches(), steps=2, variant=variant)
        assert set(metrics) == {"top1_acc", "second_acc", "pair_acc"}
        for v in metrics.values():
            assert 0.0 <= v <= 1.0
        # pair requires both correct, so it can't exceed either individual accuracy
        assert metrics["pair_acc"] <= min(metrics["top1_acc"], metrics["second_acc"]) + 1e-9
