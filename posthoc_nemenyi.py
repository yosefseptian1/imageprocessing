import os
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata
from itertools import combinations
from math import sqrt

OUT = "./outputs"

print("Loading data...")

# --------------------------
# Load ground truth & predictions
# --------------------------
data = np.load(os.path.join(OUT, "flood_data.npz"))
gt_masks = data["masks"]

preds = {
    "K-Medoids": np.load(os.path.join(OUT, "pred_kmedoids.npy")),
    "GMM":       np.load(os.path.join(OUT, "pred_gmm.npy")),
    "KNN":       np.load(os.path.join(OUT, "pred_knn.npy")),
    "U-Net":     np.load(os.path.join(OUT, "u_net.npy")),
}

# --------------------------
# IoU function
# --------------------------
def iou_single(gt, pred):
    gt = gt.flatten().astype(int)
    pred = pred.flatten().astype(int)
    TP = ((gt == 1) & (pred == 1)).sum()
    FP = ((gt == 0) & (pred == 1)).sum()
    FN = ((gt == 1) & (pred == 0)).sum()
    denom = TP + FP + FN
    return TP / denom if denom > 0 else 0

# --------------------------
# Build DataFrame long-format
# --------------------------
rows = []
methods = list(preds.keys())
for i in range(len(gt_masks)):
    for m in methods:
        score = iou_single(gt_masks[i], preds[m][i])
        rows.append([i, m, score])

df_long = pd.DataFrame(rows, columns=["image", "method", "iou"])

# Pivot ke wide-format
df_wide = df_long.pivot(index="image", columns="method", values="iou")

print("\n=== WIDE FORMAT DATA ===")
print(df_wide.head())

# --------------------------
# Friedman test
# --------------------------
scores_arrays = [df_wide[m].values for m in methods]
stat, p = friedmanchisquare(*scores_arrays)
print("\n===== FRIEDMAN TEST =====")
print(f"Chi-square statistic = {stat:.4f}")
print(f"p-value = {p:.6f}")

if p > 0.05:
    print("→ Tidak ada perbedaan signifikan antara metode (p > 0.05)")
    exit()
else:
    print("→ Ada perbedaan signifikan antara metode (p ≤ 0.05)")
    print("\n===== Lanjutkan uji post-hoc Nemenyi =====")

# --------------------------
# Rank tiap blok (higher IoU = rank 1)
# --------------------------
ranks_array = np.array([rankdata(-row) for row in df_wide.values])
ranks = pd.DataFrame(ranks_array, columns=methods)

# Mean rank per metode sebagai Series
mean_ranks = ranks.mean()

print("\nMean ranks per method:")
print(mean_ranks)

# Nemenyi critical difference
n = df_wide.shape[0]  # jumlah blok
k = len(methods)       # jumlah metode
q_alpha = 2.569
cd = q_alpha * sqrt(k*(k+1)/(6*n))

# Tentukan pasangan signifikan
pairs = list(combinations(methods, 2))
results = []
for m1, m2 in pairs:
    diff = abs(mean_ranks[m1] - mean_ranks[m2])
    signif = diff > cd
    results.append([m1, m2, mean_ranks[m1], mean_ranks[m2], diff, cd, signif])

df_nemenyi = pd.DataFrame(results, columns=[
    "method1", "method2", "mean_rank1", "mean_rank2", "diff", "critical_diff", "significant"
])

print("\n=== POST-HOC NEMENYI RESULTS ===")
print(df_nemenyi)

# Simpan CSV
out_file = os.path.join(OUT, "posthoc_nemenyi_manual.csv")
df_nemenyi.to_csv(out_file, index=False)
print("\nSaved →", out_file)