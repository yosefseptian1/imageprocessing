# shapiro_test.py
import os
import numpy as np
from scipy.stats import shapiro

OUT = "./outputs"

def shapiro_check(name, scores):
    w, p = shapiro(scores)
    print(f"\n=== {name} ===")
    print(f"Shapiro-Wilk W = {w:.4f}, p-value = {p:.6f}")

    if p > 0.05:
        print("→ Data berdistribusi NORMAL (p > 0.05)")
    else:
        print("→ Data TIDAK NORMAL (p ≤ 0.05)")
    return p


# ============================
# LOAD DATA (per-image IoU)
# ============================
print("Loading data...")

data = np.load(os.path.join(OUT, "flood_data.npz"))
gt_masks = data["masks"]

preds = {
    "K-Medoids": np.load(os.path.join(OUT, "pred_kmedoids.npy")),
    "GMM":       np.load(os.path.join(OUT, "pred_gmm.npy")),
    "KNN":       np.load(os.path.join(OUT, "pred_knn.npy")),
    "U-Net":     np.load(os.path.join(OUT, "u_net.npy"))
}


# ============================
# IoU FUNCTION
# ============================
def iou_single(gt, pred):
    gt = gt.flatten().astype(int)
    pred = pred.flatten().astype(int)

    TP = ((gt == 1) & (pred == 1)).sum()
    FP = ((gt == 0) & (pred == 1)).sum()
    FN = ((gt == 1) & (pred == 0)).sum()

    denom = TP + FP + FN
    return TP / denom if denom > 0 else 0


# ============================
# COMPUTE IoU PER IMAGE
# ============================
iou_scores = {}

for name, p in preds.items():
    scores = []
    for i in range(len(gt_masks)):
        scores.append(iou_single(gt_masks[i], p[i]))
    iou_scores[name] = np.array(scores)

print("\n=== SHAPIRO–WILK NORMALITY TEST ===")

for name, arr in iou_scores.items():
    shapiro_check(name, arr)