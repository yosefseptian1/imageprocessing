import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

OUT = "./outputs"
os.makedirs(OUT, exist_ok=True)

# --------------------------------------------------------------------
# LOAD DATASET
# --------------------------------------------------------------------
print("Loading dataset...")
data = np.load(os.path.join(OUT, 'flood_data.npz'))
images = data["images"]
masks = data["masks"]

n, h, w, c = images.shape
pixels = images.reshape((-1, 3)).astype(float)
labels = masks.reshape((-1,))  # 0/1

# --------------------------------------------------------------------
# SAMPLING (AGAR TRAINING TIDAK BERAT)
# --------------------------------------------------------------------
print("Sampling training pixels...")
rng = np.random.default_rng(42)
sample_size = 15000

idx = rng.choice(len(pixels), size=sample_size, replace=False)
X_sample = pixels[idx]
y_sample = labels[idx]

# --------------------------------------------------------------------
# NORMALISASI
# --------------------------------------------------------------------
print("Scaling pixels...")
scaler = StandardScaler()
X_sample_scaled = scaler.fit_transform(X_sample)
pixels_scaled = scaler.transform(pixels)

# --------------------------------------------------------------------
# TRAINING KNN
# --------------------------------------------------------------------
print("Training KNN Classifier...")

knn = KNeighborsClassifier(
    n_neighbors=3,
    weights="distance"
)

knn.fit(X_sample_scaled, y_sample)

# --------------------------------------------------------------------
# PREDICT FULL IMAGE
# --------------------------------------------------------------------
print("Predicting all pixels...")
pred_flat = knn.predict(pixels_scaled)

pred_mask = pred_flat.reshape((n, h, w))

# SAVE
np.save(os.path.join(OUT, "pred_knn.npy"), pred_mask)
np.savez(os.path.join(OUT, "pixel_classifier_preds.npz"), knn=pred_mask)

print("Saved KNN pixel classifier predictions!")
print("Done.")