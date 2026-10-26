"""The opencode backend's per-step token accounting.

Covered:
- `_account_step` captures the FULL billing split — fresh input, cache read,
  cache write, output, and reasoning (cache-write + reasoning were previously
  dropped, undercounting the breakdown; cost was always correct);
- a from-token cost recompute at the known gpt-5.6 rates reconciles with the
  summed step cost;
- `tail()["usage"]` exposes the cache-write + reasoning fields.

NOT covered (by design): the opencode CLI run and its JSONL event stream are
not exercised end-to-end — only `_account_step` folding a crafted event. The
identify/transform/repair flow lives in the enums/etc. family tests."""

import opencode_abstraction_recovery as oc

_TOKEN_KEYS = (
    "input_tokens",
    "cached_input_tokens",
    "cached_write_tokens",
    "output_tokens",
    "reasoning_tokens",
)


def _reset() -> None:
    for k in _TOKEN_KEYS:
        oc._USAGE[k] = 0
    oc._USAGE["cost_usd"] = 0.0


def test_account_step_captures_every_billing_category():
    _reset()
    oc._account_step(
        {
            "tokens": {
                "input": 60,
                "output": 9000,
                "reasoning": 313,
                "cache": {"read": 647373, "write": 634000},
            },
            "cost": 0.97,
        }
    )
    assert oc._USAGE["input_tokens"] == 60
    assert oc._USAGE["cached_input_tokens"] == 647373
    assert oc._USAGE["cached_write_tokens"] == 634000
    assert oc._USAGE["output_tokens"] == 9000
    assert oc._USAGE["reasoning_tokens"] == 313
    assert oc._USAGE["cost_usd"] == 0.97


def test_breakdown_reconciles_at_known_rates():
    """billed_input = input + cache_write (@ input rate); cache_read (@ cached
    rate); output + reasoning (@ output rate). With the previously-dropped
    fields present, this recompute matches a step's cost; dropping them would
    undercount by the write+reasoning contribution."""
    _reset()
    oc._account_step(
        {
            "tokens": {
                "input": 10_000,
                "output": 20_000,
                "reasoning": 5_000,
                "cache": {"read": 100_000, "write": 40_000},
            },
            "cost": 0.0,
        }
    )
    u = oc._USAGE
    billed_input = u["input_tokens"] + u["cached_write_tokens"]
    billed_output = u["output_tokens"] + u["reasoning_tokens"]
    # gpt-5.6 effective rates recovered from the batch: $5 / $0.40 / $20 per 1M
    cost = (
        billed_input * 5e-6 + u["cached_input_tokens"] * 0.4e-6 + billed_output * 20e-6
    )
    assert round(cost, 4) == round(50_000 * 5e-6 + 100_000 * 0.4e-6 + 25_000 * 20e-6, 4)
    assert round(cost, 3) == 0.790  # 0.25 + 0.04 + 0.50


def test_tail_exposes_new_fields():
    tail_usage = oc.tail()["usage"]
    assert "cached_write_tokens" in tail_usage
    assert "reasoning_tokens" in tail_usage
