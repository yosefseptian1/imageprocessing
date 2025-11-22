import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

OUT = "./outputs"
os.makedirs(OUT, exist_ok=True)

# Load dataset
data = np.load(os.path.join(OUT, 'flood_data.npz'))
images = data['images']
masks = data['masks']

n, h, w, c = images.shape
pixels = images.reshape((-1, 3)).astype(float)

# Scaling
scaler = StandardScaler()
pix_scaled = scaler.fit_transform(pixels)

masks_flat = masks.reshape((-1,))


# ---------------------------------------------------
# SIMPLE K-MEDOIDS USING SAMPLING (FAST!)
# ---------------------------------------------------

def distance(a, b):
    return np.linalg.norm(a - b)


def kmedoids_fast(X, k=2, sample_size=5000, max_iter=20):
    """K-Medoids that runs only on a subset of the dataset."""
    rng = np.random.default_rng(42)

    # SAMPLE ONLY FEW PIXELS to avoid 1.2TB RAM
    idx = rng.choice(len(X), size=sample_size, replace=False)
    Xs = X[idx]

    # initialize medoids from sample
    medoid_idx = rng.choice(sample_size, size=k, replace=False)
    medoids = Xs[medoid_idx]

    for _ in range(max_iter):
        # assign sample pixels
        distances = np.array([[distance(x, m) for m in medoids] for x in Xs])
        labels = np.argmin(distances, axis=1)

        new_medoids = []
        for cluster in range(k):
            cluster_points = Xs[labels == cluster]
            if len(cluster_points) == 0:
                new_medoids.append(medoids[cluster])
                continue

            # compute sum of distances
            dist_sum = np.sum(
                np.linalg.norm(
                    cluster_points[:, None] - cluster_points[None, :], axis=2
                ),
                axis=1
            )
            new_medoids.append(cluster_points[np.argmin(dist_sum)])

        new_medoids = np.array(new_medoids)

        if np.allclose(new_medoids, medoids):
            break
        medoids = new_medoids

    # ASSIGN ALL PIXELS (NO 1TB RAM!)
    all_dist = np.array([[distance(x, m) for m in medoids] for x in X])
    full_labels = np.argmin(all_dist, axis=1)

    return full_labels


# ---------------------------------------------------
# MAP CLUSTER → LABEL (0/1)
# ---------------------------------------------------
def map_clusters_to_labels(labels, truth):
    mapping = {}
    for cluster in np.unique(labels):
        idx = labels == cluster
        maj = np.round(truth[idx].mean()).astype(int)
        mapping[cluster] = maj
    return np.vectorize(mapping.get)(labels)


# ---------------------------------------------------
# RUN FAST K-MEDOIDS
# ---------------------------------------------------
print("Running FAST K-Medoids...")

km_labels = kmedoids_fast(pix_scaled, k=2)
km_mapped = map_clusters_to_labels(km_labels, masks_flat)

km_pred = km_mapped.reshape((n, h, w))
np.save(os.path.join(OUT, "pred_kmedoids.npy"), km_pred)

print("Saved FAST K-Medoids predictions")


# ---------------------------------------------------
# RUN GMM
# ---------------------------------------------------
print("Running GMM...")

gmm = GaussianMixture(n_components=2, covariance_type="tied", random_state=42)
gmm_labels = gmm.fit_predict(pix_scaled)
gmm_mapped = map_clusters_to_labels(gmm_labels, masks_flat)

gmm_pred = gmm_mapped.reshape((n, h, w))
np.save(os.path.join(OUT, "pred_gmm.npy"), gmm_pred)

print("Saved GMM predictions")

np.savez(os.path.join(OUT, "clustering_preds.npz"),
         kmedoids=km_pred,
         gmm=gmm_pred)

print("All clustering done and saved.")
