"""
Synthetic control experiment — non-circular Superiority Index validation.

This does NOT touch any real predictor code or checkpoints. It constructs
independent test cases directly from the three validity-gate criteria
(Lead fraction >= 0.8, Correlation >= 0.9, Noise margin in [0.05, 0.9])
without reverse-engineering the Superiority Index formula.

Part 1 — 7 validity-gate failures (all non-empty subsets of Lead / Correlation / Noise)
         Expected: gate FAIL and Superiority Index = 0.0 for every signal.

Part 2 — 4 ordered passing signals (barely passing -> moderate -> strong -> ideal oracle)
         Expected: gate PASS, 0 < SI <= 1.0, and strictly increasing SI across tiers.

Run:
    python 06_Code/scripts/run_control_experiment.py

Output folder: ./controls_results/
    summary_table.csv
    detailed_results.json

The script exits with status 1 if any assertion fails.
"""

import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(REPO_ROOT, "06_Code") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "06_Code"))

from src.quality_score import (
    CORR_PERFECT,
    CORR_THRESH,
    LEAD_PERFECT,
    LEAD_THRESH,
    NOISE_HI,
    NOISE_LO,
    NOISE_PERFECT,
    passes,
    superiority_index,
    superiority_index_from_result,
)

TOL = 1e-4

OUT_DIR = os.path.join(REPO_ROOT, "controls_results")
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Evaluation pipeline for a synthetic metric signal
# ---------------------------------------------------------------------------

def evaluate_metrics(lead_frac, rho, noise_margin, corr_thresh=CORR_THRESH):
    """Run the three raw metrics through the validity gate and Superiority Index.

    Returns a result dict compatible with passes() / superiority_index_from_result().
    """
    result = {
        "lead_frac": float(lead_frac),
        "rho": float(rho),
        "mean_rel_lead": float(noise_margin),
        "noise_margin": float(noise_margin),
        "n_firing": 5,  # metric-level signals assume a full firing set
    }
    gate_pass = passes(result, corr_thresh)
    si = superiority_index_from_result(result, corr_thresh=corr_thresh)
    result["passed"] = gate_pass
    result["superiority_index"] = si
    return result


# ---------------------------------------------------------------------------
# Part 1 — 7 failing signals (every non-empty subset of the three gate checks)
# ---------------------------------------------------------------------------
# Passing reference values used when a dimension is NOT the failure mode:
#   Lead = 1.0, Correlation = 0.95, Noise = 0.5
# Failing values:
#   Lead = 0.6 (< 0.8), Correlation = 0.7 (< 0.9), Noise = 0.01 (out of window)

_PASS_LEAD = LEAD_PERFECT
_PASS_CORR = 0.95
_PASS_NOISE = NOISE_PERFECT
_FAIL_LEAD = 0.6
_FAIL_CORR = 0.7
_FAIL_NOISE = 0.01  # below NOISE_LO; also could use 0.95 (> NOISE_HI)

FAILING_SIGNALS = [
    {
        "id": 1,
        "name": "fail_lead_only",
        "lead_frac": _FAIL_LEAD,
        "rho": _PASS_CORR,
        "noise_margin": _PASS_NOISE,
        "expected_si": 0.0,
        "failure_modes": ("lead",),
    },
    {
        "id": 2,
        "name": "fail_corr_only",
        "lead_frac": _PASS_LEAD,
        "rho": _FAIL_CORR,
        "noise_margin": _PASS_NOISE,
        "expected_si": 0.0,
        "failure_modes": ("corr",),
    },
    {
        "id": 3,
        "name": "fail_noise_only",
        "lead_frac": _PASS_LEAD,
        "rho": _PASS_CORR,
        "noise_margin": _FAIL_NOISE,
        "expected_si": 0.0,
        "failure_modes": ("noise",),
    },
    {
        "id": 4,
        "name": "fail_lead_corr",
        "lead_frac": _FAIL_LEAD,
        "rho": _FAIL_CORR,
        "noise_margin": _PASS_NOISE,
        "expected_si": 0.0,
        "failure_modes": ("lead", "corr"),
    },
    {
        "id": 5,
        "name": "fail_lead_noise",
        "lead_frac": _FAIL_LEAD,
        "rho": _PASS_CORR,
        "noise_margin": _FAIL_NOISE,
        "expected_si": 0.0,
        "failure_modes": ("lead", "noise"),
    },
    {
        "id": 6,
        "name": "fail_corr_noise",
        "lead_frac": _PASS_LEAD,
        "rho": _FAIL_CORR,
        "noise_margin": _FAIL_NOISE,
        "expected_si": 0.0,
        "failure_modes": ("corr", "noise"),
    },
    {
        "id": 7,
        "name": "fail_all_three",
        "lead_frac": _FAIL_LEAD,
        "rho": _FAIL_CORR,
        "noise_margin": _FAIL_NOISE,
        "expected_si": 0.0,
        "failure_modes": ("lead", "corr", "noise"),
    },
]


# ---------------------------------------------------------------------------
# Part 2 — 4 independent passing signals (ordered by quality from the 3 rules)
# ---------------------------------------------------------------------------

PASSING_SIGNALS = [
    {
        "id": 8,
        "name": "pass_barely",
        "lead_frac": 0.80,
        "rho": 0.91,
        "noise_margin": 0.06,
        "expected_gate_pass": True,
    },
    {
        "id": 9,
        "name": "pass_moderate",
        "lead_frac": 0.90,
        "rho": 0.94,
        "noise_margin": 0.20,
        "expected_gate_pass": True,
    },
    {
        "id": 10,
        "name": "pass_strong",
        "lead_frac": 1.00,
        "rho": 0.97,
        "noise_margin": 0.35,
        "expected_gate_pass": True,
    },
    {
        "id": 11,
        "name": "pass_ideal_oracle",
        "lead_frac": LEAD_PERFECT,
        "rho": CORR_PERFECT,
        "noise_margin": NOISE_PERFECT,
        "expected_gate_pass": True,
    },
]

for sig in FAILING_SIGNALS:
    sig["expected_gate_pass"] = False

ALL_SIGNALS = FAILING_SIGNALS + PASSING_SIGNALS
assert len(ALL_SIGNALS) == 11, f"expected 11 signals, got {len(ALL_SIGNALS)}"


# ---------------------------------------------------------------------------
# Run pipeline + strict assertions
# ---------------------------------------------------------------------------

def main():
    print("=" * 72)
    print("Control experiment — 11 non-circular Superiority Index signals")
    print("=" * 72)
    print(
        f"Gate: Lead>={LEAD_THRESH}, Corr>={CORR_THRESH}, "
        f"Noise in [{NOISE_LO}, {NOISE_HI}]"
    )
    print(
        f"Perfect: Lead={LEAD_PERFECT}, Corr={CORR_PERFECT}, "
        f"Noise={NOISE_PERFECT}"
    )
    print(f"Assertion tolerance: {TOL}")
    print()

    rows = []
    failures = []
    passing_sis = []

    for sig in ALL_SIGNALS:
        result = evaluate_metrics(
            sig["lead_frac"], sig["rho"], sig["noise_margin"]
        )
        got = result["superiority_index"]
        gate_ok = bool(result["passed"]) == sig["expected_gate_pass"]

        # Direct formula check (same pipeline path, explicit call).
        got_direct = superiority_index(
            sig["lead_frac"], sig["rho"], sig["noise_margin"]
        )
        if abs(got_direct - got) > TOL:
            failures.append(
                f"  [{sig['id']:02d}] {sig['name']}: "
                f"pipeline SI ({got:.8f}) != direct SI ({got_direct:.8f})"
            )

        if sig["expected_gate_pass"]:
            si_ok = 0.0 < got <= 1.0 + TOL
            if not si_ok:
                failures.append(
                    f"  [{sig['id']:02d}] {sig['name']}: "
                    f"expected 0 < SI <= 1.0, got {got:.8f}"
                )
            passing_sis.append((sig["name"], got))
        else:
            si_ok = abs(got - 0.0) <= TOL
            if not si_ok:
                failures.append(
                    f"  [{sig['id']:02d}] {sig['name']}: "
                    f"expected SI=0.0, got {got:.8f}"
                )

        if not gate_ok:
            failures.append(
                f"  [{sig['id']:02d}] {sig['name']}: "
                f"expected gate_pass={sig['expected_gate_pass']}, got {result['passed']}"
            )

        ok = gate_ok and si_ok and (abs(got_direct - got) <= TOL)
        status = "OK" if ok else "FAIL"
        print(
            f"[{sig['id']:02d}] {sig['name']:<22} "
            f"lead={sig['lead_frac']:.4f}  rho={sig['rho']:.4f}  "
            f"noise={sig['noise_margin']:.4f}  "
            f"gate={'PASS' if result['passed'] else 'FAIL'}  "
            f"SI={got:.6f}  [{status}]"
        )

        rows.append({
            "id": sig["id"],
            "name": sig["name"],
            "lead_frac": sig["lead_frac"],
            "rho": sig["rho"],
            "noise_margin": sig["noise_margin"],
            "gate_pass": bool(result["passed"]),
            "expected_gate_pass": sig["expected_gate_pass"],
            "superiority_index": got,
            "assertion_ok": ok,
            "failure_modes": list(sig.get("failure_modes", [])),
        })

    # Verify strict monotonic ranking across the 4 independent passing tiers.
    for (name_a, si_a), (name_b, si_b) in zip(passing_sis, passing_sis[1:]):
        if not (si_a < si_b):
            failures.append(
                f"  Ranking failure: {name_a} (SI={si_a:.6f}) "
                f"is not < {name_b} (SI={si_b:.6f})"
            )

    print()

    # -----------------------------------------------------------------------
    # Write outputs
    # -----------------------------------------------------------------------
    csv_path = os.path.join(OUT_DIR, "summary_table.csv")
    fieldnames = [
        "id", "name", "lead_frac", "rho", "noise_margin",
        "gate_pass", "expected_gate_pass", "superiority_index", "assertion_ok",
    ]
    with open(csv_path, "w") as f:
        f.write(",".join(fieldnames) + "\n")
        for row in rows:
            vals = []
            for k in fieldnames:
                v = row[k]
                if isinstance(v, float):
                    vals.append(f"{v:.6f}")
                else:
                    vals.append(str(v))
            f.write(",".join(vals) + "\n")
    print(f"Wrote {csv_path}")

    detailed = {
        "description": (
            "11 non-circular synthetic Superiority Index signals: "
            "7 validity-gate failures + 4 independent ordered passing tiers."
        ),
        "tolerance": TOL,
        "gate": {
            "lead_thresh": LEAD_THRESH,
            "corr_thresh": CORR_THRESH,
            "noise_lo": NOISE_LO,
            "noise_hi": NOISE_HI,
        },
        "perfect": {
            "lead": LEAD_PERFECT,
            "corr": CORR_PERFECT,
            "noise": NOISE_PERFECT,
        },
        "formula": (
            "SI = 0 if gate fails; else "
            "mean( (L-0.8)/0.2, (rho-0.9)/0.1, (noise-0.05)/0.45 )"
        ),
        "n_signals": len(rows),
        "signals": rows,
        "ranking_order_ok": all(
            a[1] < b[1] for a, b in zip(passing_sis, passing_sis[1:])
        ),
        "all_assertions_passed": len(failures) == 0,
    }
    json_path = os.path.join(OUT_DIR, "detailed_results.json")
    with open(json_path, "w") as f:
        json.dump(detailed, f, indent=2)
    print(f"Wrote {json_path}")

    # -----------------------------------------------------------------------
    # Hard fail on any discrepancy
    # -----------------------------------------------------------------------
    if failures:
        print()
        print("ASSERTION FAILURES — criteria do not fit:")
        for line in failures:
            print(line)
        print()
        print(f"{len(failures)} discrepancy(ies). Exiting with status 1.")
        sys.exit(1)

    print()
    print(
        "All 11 assertions passed: "
        "7 failing signals -> SI = 0.0; "
        "4 independent passing tiers -> 0 < SI(barely) < SI(moderate) < SI(strong) < SI(ideal)."
    )
    print("Done. All outputs in:", OUT_DIR)


if __name__ == "__main__":
    main()
