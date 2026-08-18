from __future__ import annotations

import math

import torch

from backend.watermark import (
    GreenlistPartitioner,
    WatermarkParameters,
    apply_top_p,
)


def test_greenlist_is_deterministic_and_keyed() -> None:
    partitioner = GreenlistPartitioner(vocab_size=1_000, green_fraction=0.25)
    key_a = partitioner.key_digest("alpha")
    key_b = partitioner.key_digest("beta")

    first = partitioner.green_mask(key_a, previous_token_id=42)
    repeat = partitioner.green_mask(key_a, previous_token_id=42)
    other_key = partitioner.green_mask(key_b, previous_token_id=42)
    other_context = partitioner.green_mask(key_a, previous_token_id=43)

    assert torch.equal(first, repeat)
    assert int(first.sum()) == 250
    assert not torch.equal(first, other_key)
    assert not torch.equal(first, other_context)


def test_top_p_keeps_at_least_one_candidate() -> None:
    logits = torch.tensor([3.0, 2.0, 1.0, 0.0])
    filtered = apply_top_p(logits, top_p=0.01)
    assert torch.isfinite(filtered).sum().item() == 1
    assert filtered[0] == logits[0]


def test_parameter_validation() -> None:
    try:
        WatermarkParameters(green_fraction=1.0)
    except ValueError as error:
        assert "green_fraction" in str(error)
    else:
        raise AssertionError("Invalid green fraction should fail")


def test_z_score_formula_reference_case() -> None:
    observed = 40
    count = 100
    gamma = 0.25
    z_score = (observed - count * gamma) / math.sqrt(count * gamma * (1 - gamma))
    assert round(z_score, 6) == 3.464102
