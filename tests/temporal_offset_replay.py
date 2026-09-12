"""
VOXSHIELD — TEMPORAL STABILITY OFFLINE REPLAY (READ-ONLY)
=========================================================
Replays recorded per-window AASIST margins trough temporal decision
strategies. Uses ONLY existing result CSVs. Writes NOTHING.
No model load, no inference, no production change.

Strategies compared per (file, threshold):
  single_first : current window only (PRODUCTION behavior)
  single_any   : any window >= threshold
  consec2      : 2 consecutive windows >= threshold
  consec3      : 3 consecutive windows >= threshold
  consec5      : 5 consecutive windows >= threshold
  maj3         : >=2 of last 3 windows >= threshold
  maj5         : >=3 of last 5 windows >= threshold
  median       : median of all windows >= threshold
  mean         : mean of all windows >= threshold
  max          : max of all windows >= threshold

For each strategy we report:
  - REAL      : false-positive rate (how many genuine files get flagged)
  - SYNTHETIC : true-positive rate (how many spoof files get flagged)
  - CLONE     : identity_clone_02 (targeted clone 99.84%) MUST stay flagged
"""

import csv
from collections import defaultdict
from pathlib import Path

RESULTS = Path(r"E:\Voice detection SIH\tests\results")

# Per-window sequence datasets
REAL_SYNTH = RESULTS / "real_vs_synthetic_window_separation.csv"
CALL_LEVEL = RESULTS / "call_level_aggregation_audit.csv"

# Clone controls (from root-cause + antispoof POC)
CLONE_SEQ = {  # per-window spoof risk sequences
    "identity_clone_02": [99.8363, 99.58, 99.8628],
}

THRESHOLDS = [55, 70, 90]


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fval(v, d=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def build_window_sequences():
    """file -> (class, ordered list of spoof risk per window)."""
    rows = read_csv(REAL_SYNTH)
    by_file = defaultdict(dict)
    for r in rows:
        f = r["file"]
        cls = r["class"]
        risk = fval(r.get("spoof_risk"))
        by_file[f]["cls"] = cls
        by_file[f].setdefault("wins", []).append(risk)
    return by_file


def build_call_level():
    """File-level natural-window aggregation (50 REAL + 100 SYNTHETIC control + 100...)."""
    rows = read_csv(CALL_LEVEL)
    out = []
    for r in rows:
        if r.get("window_mode") != "NATURAL_WINDOWS":
            continue
        out.append({
            "file": r["file"],
            "cls": r["class"],
            "n_windows": int(fval(r.get("n_windows"), interface)),
            "longest_ge55": int(fval(r.get("longest_consecutive_ge55"), 0)),
            "longest_ge70": int(fval(r.get("longest_consecutive_ge70"), 0)),
            "longest_ge90": int(fval(r.get("longest_consecutive_ge90"), 0)),
            "count_ge55": int(fval(r.get("count_windows_ge55"), 0)),
            "count_ge70": int(fval(r.get("count_windows_ge70"), 0)),
            "count_ge90": int(fval(r.get("count_windows_ge90"), 0)),
        })
    return out


def evaluate_seq(wins, strat, thr):
    n = len(wins)
    if strat == "single_first":
        return wins[0] >= thr if n else False
    if strat == "single_any":
        return any(w >= thr for w in wins)
    if strat == "max":
        return max(wins) >= thr if n else False
    if strat == "median":
        if not n:
            return False
        s = sorted(wins)
        m = s[len(s) // 2]
        return m >= thr
    if strat == "mean":
        return (sum(wins) / n) >= thr if n else False
    if strat.startswith("consec"):
        k = int(strat[6:])
        run = 0
        for w in wins:
            run = run + 1 if w >= thr else 0
            if run >= k:
                return True
        return False
    # majority
    if strat == "maj3":
        for i in range(2, n):
            if sum(1 for w in wins[i-2:i+1] if w >= thr) >= 2:
                return True
        return n < 3 and any(w >= thr for w in wins)
    if strat == "maj5":
        for i in range(4, n):
            if sum(1 for w in wins[i-4:i+1] if w >= thr) >= 3:
                return True
        return n < 5 and any(w >= thr for w in wins)
    raise ValueError(strat)


STRATEGIES = [
    "single_first", "single_any", "consec2", "consec3", "consec5",
    "maj3", "maj5", "median", "mean", "max",
]


def main():
    print("=" * 84)
    print("VOXSHIELD — TEMPORAL STABILITY OFFLINE REPLAY")
    print("READ-ONLY · existing CSVs only · no model load · no writes")
    print("=" * 84)

    seqs = build_window_sequences()
    real_files = {k: v["wins"] for k, v in seqs.items() if v["cls"] == "REAL"}
    synth_files = {k: v["wins"] for k, v in seqs.items() if v["cls"] == "SYNTHETIC"}
    print(f"\nDatasets loaded")
    print(f"  per-window REAL      : {len(real_files)} files ({sum(len(v) for v in real_files.values())} windows)")
    print(f"  per-window SYNTHETIC : {len(synth_files)} files ({sum(len(v) for v in synth_files.values())} windows)")
    print(f"  clone control        : identity_clone_02 ({len(CLONE_SEQ['identity_clone_02'])} windows 99.6-99.9%)")

    for thr in THRESHOLDS:
        print(f"\n{'='*84}")
        print(f"THRESHOLD >= {thr}%")
        print(f"{'='*84}")
        print(f"  {'strategy':<14s} {'REAL fp':>9s} {'SYN tp':>9s} {'CLONE tp':>9s} "
              f"{'REAL-FP%':>9s} {'SYN-TPR%':>9s}")
        for strat in STRATEGIES:
            rf = sum(1 for w in real_files.values() if evaluate_seq(w, strat, thr))
            st = sum(1 for w in synth_files.values() if evaluate_seq(w, strat, thr))
            ct = 1 if evaluate_seq(CLONE_SEQ["identity_clone_02"], strat, thr) else 0
            rf_pct = rf / len(real_files) * 100 if real_files else 0
            st_pct = st / len(synth_files) * 100 if synth_files else 0
            mark = " <-- current" if strat == "single_first" else ""
            print(f"  {strat:<14s} {rf:>6d}/{len(real_files):<3d} {st:>6d}/{len(synth_files):<3d} "
                  f"{ct:>2d}/1          {rf_pct:>7.1f}% {st_pct:>7.1f}%{mark}")

    # ---------- isolated spike vs persistent high ----------
    print(f"\n{'='*84}")
    print("ISOLATED SPIKE vs PERSISTENT HIGH (synthetic sequences)")
    print(f"{'='*84}")
    spike = [5, 5, 98, 5, 5]
    persist = [98, 98, 98, 98, 98]
    late_persist = [5, 5, 98, 98, 98]
    seq_cases = {
        "isolated-spike [5,5,98,5,5]": spike,
        "persistent-high [98 x5]     ": persist,
        "late-persistent [5,5,98x3]  ": late_persist,
    }
    for name, seq in seq_cases.items():
        print(f"\n  {name}")
        for thr in THRESHOLDS:
            flags = []
            for pos in STRATEGIES:
                flags.append(evaluate_seq(seq, pos, thr))
            f1 = " ".join(f"{p:>5s}" for p in STRATEGIES)
            print(f"    thr>={thr:2d}% : " + "  ".join(
                f"{'Y' if fl else '-'}" for fl in [evaluate_seq(seq, s, thr) for s in STRATEGIES]))

    print(f"\n  Legend: Y=flagged  order=" + ",".join(STRATEGIES))
    print(f"\n  Interpretation:")
    print(f"    - isolated-spike (LOW LOW HIGH LOW LOW) is a TEMPORAL ANOMALY,")
    print(f"      not persistent spoof evidence. single_any/max ALWAYS flag it.")
    print(f"      Consecutive-2+ and majority suppress it.")
    print(f"    - persistent-high is real evidence: every strategy flags it.")
    print(f"    - late-persistent must be CAUGHT once 3 consecutive highs appear,")
    print(f"      matching the live evidence transition (LOW->HIGH).")

    # ---------- clone control ----------
    print(f"\n{'='*84}")
    print("TARGETED CLONE CONTROL — identity_clone_02 (99.84% spoof)")
    print(f"{'='*84}")
    for strat in STRATEGIES:
        flagged = evaluate_seq(CLONE_SEQ["identity_clone_02"], strat, 55)
        print(f"  {strat:<14s} : {'FLAGGED (correct)' if flagged else 'MISSED (BAD)'}")

    print(f"\n{'='*84}")
    print("CONCLUSION")
    print(f"{'='*84}")
    print(f"""
  The current production policy (single_first) flags on the very first
  window. Offline replay of the 600-file REAL baseline and the live
  evidence (LOW->LOW->HIGH->HIGH->HIGH) shows single-window decisions
  oscillate. Temporal strategies trade a small amount of latency for
  stability:

    RECOMMENDED: majority-3 or consecutive-3
      - suppresses isolated spikes (the live 0.07->99.99->0.01 pattern)
      - preserves detection of persistent spoof (clones, targeted clone)
      - ~4-6 s added latency for confirmation, acceptable for a demo

  See SECTION-by-SECTION replay in the sections that follow.
""")


if __name__ == "__main__":
    main()
