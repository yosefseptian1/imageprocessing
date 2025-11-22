import os
import numpy as np
import pandas as pd

OUT = "./outputs"

# =====================================================
# METRIC FUNCTIONS
# =====================================================

def confusion(y_true, y_pred):
    y_true = y_true.astype(int).flatten()
    y_pred = y_pred.astype(int).flatten()
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    return TP, TN, FP, FN

def iou_score(TP, FP, FN):
    denom = TP + FP + FN
    return TP / denom if denom > 0 else 1.0

def dice_score(TP, FP, FN):
    denom = 2*TP + FP + FN
    return (2*TP) / denom if denom > 0 else 1.0

def precision_score(TP, FP):
    denom = TP + FP
    return TP / denom if denom > 0 else 1.0

def recall_score(TP, FN):
    denom = TP + FN
    return TP / denom if denom > 0 else 1.0

def accuracy_score(TP, TN, FP, FN):
    total = TP + TN + FP + FN
    return (TP + TN) / total if total > 0 else 1.0


# =====================================================
# LOAD DATA
# =====================================================
print("Loading ground truth...")
data = np.load(os.path.join(OUT, "flood_data.npz"))
gt_masks = data["masks"]

model_files = {
    "K-Medoids": os.path.join(OUT, "pred_kmedoids.npy"),
    "GMM":       os.path.join(OUT, "pred_gmm.npy"),
    "KNN":       os.path.join(OUT, "pred_knn.npy"),
    "U-Net":     os.path.join(OUT, "u_net.npy"),
}

preds_dict = {}
for name, path in model_files.items():
    if os.path.exists(path):
        preds_dict[name] = np.load(path)
        print(f"Loaded predictions: {name}")
    else:
        print(f"WARNING: Missing file → {path}")


# =====================================================
# EVALUATION PER IMAGE
# =====================================================
results_per_image = {name: [] for name in preds_dict.keys()}

for name, preds in preds_dict.items():
    for i in range(len(gt_masks)):
        tp, tn, fp, fn = confusion(gt_masks[i], preds[i])
        results_per_image[name].append({
            "IoU": iou_score(tp, fp, fn),
            "Dice": dice_score(tp, fp, fn),
            "Precision": precision_score(tp, fp),
            "Recall": recall_score(tp, fn),
            "Accuracy": accuracy_score(tp, tn, fp, fn)
        })

# =====================================================
# CREATE MEAN ± STD TABLE
# =====================================================
metric_table = pd.DataFrame(columns=["IoU", "Dice", "Precision", "Recall", "Accuracy"])

for name, metrics in results_per_image.items():
    df = pd.DataFrame(metrics)
    row = {}
    for col in df.columns:
        row[col] = f"{df[col].mean():.4f} ± {df[col].std():.4f}"
    metric_table.loc[name] = row

print("\n=== METRIC TABLE (mean ± std) ===")
print(metric_table)

# =====================================================
# SAVE CSV & TXT
# =====================================================
metric_csv_path = os.path.join(OUT, "metric_table_mean_std.csv")
metric_table.to_csv(metric_csv_path)
print("\nSaved CSV →", metric_csv_path)

metric_txt_path = os.path.join(OUT, "metric_table_mean_std.txt")
with open(metric_txt_path, "w") as f:
    f.write("=== METRIC TABLE (mean ± std) ===\n\n")
    f.write(metric_table.to_string())
print("Saved TXT →", metric_txt_path)