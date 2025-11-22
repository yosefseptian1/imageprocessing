# evaluate_full_metrics.py
import os
import numpy as np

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

# Prediction files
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
# EVALUATION
# =====================================================
results = {}

print("\nEvaluating metrics...\n")

for name, preds in preds_dict.items():
    TP = TN = FP = FN = 0

    for i in range(len(gt_masks)):
        tp, tn, fp, fn = confusion(gt_masks[i], preds[i])
        TP += tp
        TN += tn
        FP += fp
        FN += fn

    IoU = iou_score(TP, FP, FN)
    Dice = dice_score(TP, FP, FN)
    Precision = precision_score(TP, FP)
    Recall = recall_score(TP, FN)
    Accuracy = accuracy_score(TP, TN, FP, FN)

    results[name] = {
        "IoU": IoU,
        "Dice": Dice,
        "Precision": Precision,
        "Recall": Recall,
        "Accuracy": Accuracy
    }


# =====================================================
# PRINT RESULTS
# =====================================================
print("=========== EVALUASI METRIC ===========")
print(f"{'Model':12} | IoU   | Dice  | Prec  | Recall | Acc")

for name, r in results.items():
    print(f"{name:12} | {r['IoU']:.4f} | {r['Dice']:.4f} | {r['Precision']:.4f} | {r['Recall']:.4f} | {r['Accuracy']:.4f}")

# =====================================================
# SAVE REPORT
# =====================================================
report_path = os.path.join(OUT, "metric_report.txt")

with open(report_path, "w") as f:
    f.write("=== METRIC REPORT (IoU, Dice, Precision, Recall, Accuracy) ===\n\n")
    for name, r in results.items():
        f.write(f"{name}\n")
        f.write(f"  IoU       : {r['IoU']:.4f}\n")
        f.write(f"  Dice      : {r['Dice']:.4f}\n")
        f.write(f"  Precision : {r['Precision']:.4f}\n")
        f.write(f"  Recall    : {r['Recall']:.4f}\n")
        f.write(f"  Accuracy  : {r['Accuracy']:.4f}\n")
        f.write("\n")

print("\nSaved full metric report →", report_path)