import pandas as pd
import numpy as np

# Contoh DataFrame IoU per gambar (sesuaikan dengan data asli)
# Kolom: Metode, Nilai per gambar
data_per_image = {
    "K-Medoids": [0.45, 0.53, 0.60, 0.49, 0.57],
    "GMM":       [0.50, 0.60, 0.55, 0.62, 0.65],
    "KNN":       [0.70, 0.74, 0.76, 0.72, 0.78],
    "U-Net":     [0.58, 0.60, 0.63, 0.59, 0.61]
}

df_per_image = pd.DataFrame(data_per_image)

# Hitung mean dan std tiap metode
mean_values = df_per_image.mean()
std_values  = df_per_image.std()

# Gabungkan menjadi format "mean ± std"
metrics_formatted = pd.DataFrame({
    "Mean ± Std IoU": [f"{mean_values[m]:.3f} ± {std_values[m]:.3f}" for m in df_per_image.columns]
}, index=df_per_image.columns)

print("=== TABEL METRIK (Mean ± Std) ===")
print(metrics_formatted)