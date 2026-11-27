"""
G36 EXACT PAIRED BOOTSTRAP from saved per-sample predictions.
Post-processing only. Replicates ARE stored, so p-values are exact
bootstrap p-values (not CI-derived approximations).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

PRED_DIR = Path(r"D:\DCIC_IDS_Project\results_all_preds\predictions")
OUT_DIR = PRED_DIR.parent / "bootstrap_G36"
OUT_DIR.mkdir(parents=True, exist_ok=True)

B = 2000
SEED = 42
EPSILONS = (0.05, 0.10, 0.20)
N_CLASSES = 15
ALPHA = 0.05

# Family A: Quality-Only vs every [8]-style selector (the question for [8])
FAMILY_A = [("Quality-Only", b) for b in
            ["Chi2-Only", "MAD-Only", "DispRatio-Only", "RFE-Only",
             "Vitorino-Consensus", "MutualInfo-Only"]]
# Family B: every reduced configuration vs Full (replaces old Table 8)
REDUCED = ["Quality-Only", "QARFS-0.25", "QARFS-0.50", "QARFS-0.75",
           "Importance-Only", "Random", "MutualInfo-Only", "Chi2-Only",
           "MAD-Only", "DispRatio-Only", "RFE-Only", "Vitorino-Consensus"]
FAMILY_B = [(a, "Full") for a in REDUCED]


def macro_f1(yt, yp):
    """Same definition as sklearn f1_score(average='macro', zero_division=0)."""
    cm = np.bincount(yt * N_CLASSES + yp,
                     minlength=N_CLASSES * N_CLASSES).reshape(N_CLASSES, N_CLASSES)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    present = (tp + fp + fn) > 0
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return float(f1[present].mean())


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    prev = 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = prev
    return adj


# ---------- load predictions ----------
y = np.load(PRED_DIR / "y_eval.npy").astype(np.int64)
n = len(y)
configs = sorted({a for a, _ in FAMILY_A + FAMILY_B} |
                 {b for _, b in FAMILY_A + FAMILY_B})

preds = {}
for c in configs:
    for eps in EPSILONS:
        preds[(c, eps)] = np.load(PRED_DIR / f"adv__{c}__eps{eps:.2f}.npy").astype(np.int64)

# sanity: our macro-F1 must equal sklearn's
for key, p in preds.items():
    ours = macro_f1(y, p)
    sk = f1_score(y, p, average="macro", zero_division=0)
    if abs(ours - sk) > 1e-12:
        raise RuntimeError(f"Macro-F1 mismatch for {key}: {ours} vs {sk}")
print("Macro-F1 implementation check: PASS")

# ---------- bootstrap: same resampled rows for every configuration ----------
keys = list(preds)
observed = {k: macro_f1(y, preds[k]) for k in keys}
reps = np.empty((B, len(keys)))
rng = np.random.default_rng(SEED)
for b in range(B):
    idx = rng.integers(0, n, size=n)
    yb = y[idx]
    for j, k in enumerate(keys):
        reps[b, j] = macro_f1(yb, preds[k][idx])
    if (b + 1) % 200 == 0:
        print(f"  replicate {b + 1}/{B}")
col = {k: j for j, k in enumerate(keys)}

np.savez_compressed(OUT_DIR / "G36_bootstrap_replicates.npz",
                    replicates=reps,
                    keys=np.array([f"{c}|{e}" for c, e in keys]))


# ---------- comparisons ----------
def run_family(name, pairs):
    rows = []
    for a, b in pairs:
        for eps in EPSILONS:
            d = reps[:, col[(a, eps)]] - reps[:, col[(b, eps)]]
            obs = observed[(a, eps)] - observed[(b, eps)]
            p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (B + 1),
                                 (np.sum(d >= 0) + 1) / (B + 1)))
            rows.append({
                "Family": name,
                "Configuration_A": a, "Configuration_B": b, "Epsilon": eps,
                "Metric": "Adversarial_Macro_F1",
                "F1_A": observed[(a, eps)], "F1_B": observed[(b, eps)],
                "Observed_Difference": obs,
                "Bootstrap_Mean_Difference": float(d.mean()),
                "95CI_Lower": float(np.percentile(d, 2.5)),
                "95CI_Upper": float(np.percentile(d, 97.5)),
                "Bootstrap_Replicates": B,
                "Bootstrap_P": p,
            })
    df = pd.DataFrame(rows)
    df["Holm_Adjusted_P"] = holm(df["Bootstrap_P"])
    df["Significant_Holm_0.05"] = df["Holm_Adjusted_P"] < ALPHA
    return df


fam_a = run_family("A_QualityOnly_vs_Vitorino8", FAMILY_A)
fam_b = run_family("B_vs_Full", FAMILY_B)
out = pd.concat([fam_a, fam_b], ignore_index=True)
out.to_csv(OUT_DIR / "G36_exact_paired_bootstrap.csv", index=False)

pd.set_option("display.width", 200)
for name, df in [("FAMILY A: Quality-Only vs [8] selectors", fam_a),
                 ("FAMILY B: each configuration vs Full", fam_b)]:
    print("\n" + "=" * 80 + f"\n{name}\n" + "=" * 80)
    print(df[["Configuration_A", "Configuration_B", "Epsilon",
              "Observed_Difference", "95CI_Lower", "95CI_Upper",
              "Holm_Adjusted_P", "Significant_Holm_0.05"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nNOTE: p-values are two-sided paired-bootstrap p-values computed from")
print(f"{B} stored replicates (exact, not CI-derived); Holm within each family.")