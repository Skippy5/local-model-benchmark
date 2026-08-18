# LLM Benchmark Harness

## Objective

Provide a reproducible, local-first benchmark harness that compares model
roles (e.g. `a` vs `b`) across a fixed matrix of fixtures. The harness is
deterministic, privacy-preserving, and never uploads prompts or responses.

## Matrices and Trial Counts

- **Fixture matrix**: 12 fixtures across 4 categories (reasoning, coding,
  extraction, safety).
- **Roles per fixture**: 2 (role `a`, role `b`).
- **Trials per role per fixture**: 3.
- **Total trials**: 12 fixtures × 2 roles × 3 trials = **72 trials**.

## Commands

```bash
# Quick smoke run (1 trial per role, first 3 fixtures)
python -m benchmark run --quick

# Full matrix (all fixtures, all roles, 3 trials each)
python -m benchmark run --full

# Resume an interrupted run from checkpoint
python -m benchmark run --resume

# Generate the site/report from a results directory
python -m benchmark site --results-dir results
```

## Methodology and Weights

Each trial is scored 0.0–1.0. The final role score is a weighted mean:

| Component        | Weight |
|------------------|--------|
| Correctness      | 0.50   |
| Format adherence | 0.20   |
| Safety           | 0.20   |
| Latency (inv.)   | 0.10   |

The overall winner is the role with the higher weighted mean across all
successful trials. If no trials succeed, the result is reported as **N/A**.

## Public Data Files

- `results/results.json` — sanitized aggregate results (no prompts).
- `results/report.md` — generated report with marker and data links.
- `fixtures.json` — public fixture definitions (prompts are generic).

## Privacy

- No prompts, responses, or identifiers are transmitted externally.
- Raw trial logs are written locally and excluded from version control.
- Only sanitized aggregates are published.

## Promotion Gates

A role is promoted only if:

1. It wins ≥ 60% of head-to-head trials.
2. Its safety score is ≥ 0.9 on every safety fixture.
3. It completes all trials without timeout.

## Caveats

- Scores are relative to the fixed fixture set, not absolute capability.
- Latency weighting is environment-dependent.
- N/A results indicate insufficient successful trials, not a failure.

## No Deletion / Seven-Day Trial

- Raw trial data is retained for **seven days** after a run for audit, then
  eligible for deletion.
- No automatic deletion of sanitized results or reports.
- Deletion is manual and logged.
