import os
import numpy as np
from scipy.stats import friedmanchisquare

OUT = "./outputs"

print("Loading data...")

# Ground truth
data = np.load(os.path.join(OUT, "flood_data.npz"))
gt_masks = data["masks"]

# Predictions
preds = {
    "K-Medoids": np.load(os.path.join(OUT, "pred_kmedoids.npy")),
    "GMM":       np.load(os.path.join(OUT, "pred_gmm.npy")),
    "KNN":       np.load(os.path.join(OUT, "pred_knn.npy")),
    "U-Net":     np.load(os.path.join(OUT, "u_net.npy")),
}

# IoU function
def iou_single(gt, pred):
    gt = gt.flatten().astype(int)
    pred = pred.flatten().astype(int)

    TP = ((gt == 1) & (pred == 1)).sum()
    FP = ((gt == 0) & (pred == 1)).sum()
    FN = ((gt == 1) & (pred == 0)).sum()

    denom = TP + FP + FN
    return TP / denom if denom > 0 else 0


# Compute IoU per method per image
iou_scores = {}

for name, p in preds.items():
    scores = []
    for i in range(len(gt_masks)):
        scores.append(iou_single(gt_masks[i], p[i]))
    iou_scores[name] = np.array(scores)

# Extract score arrays
kmed = iou_scores["K-Medoids"]
gmm  = iou_scores["GMM"]
knn  = iou_scores["KNN"]
unet = iou_scores["U-Net"]

# Friedman test
stat, p = friedmanchisquare(kmed, gmm, knn, unet)

print("\n===== FRIEDMAN TEST =====")
print(f"Chi-square statistic = {stat:.4f}")
print(f"p-value = {p:.6f}")

if p <= 0.05:
    print("→ Ada perbedaan signifikan antara metode (p ≤ 0.05)")
    print("  Lanjutkan uji post-hoc Nemenyi.")
else:
    print("→ Tidak ada perbedaan signifikan antara metode (p > 0.05)")