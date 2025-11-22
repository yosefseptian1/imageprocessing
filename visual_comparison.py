# visual_qualitative_analysis.py
import os
import numpy as np
import matplotlib.pyplot as plt

OUT = "./outputs"

print("Loading dataset & predictions...")

data = np.load(os.path.join(OUT, "flood_data.npz"))
images = data["images"]
masks = data["masks"]

pred_kmed = np.load(os.path.join(OUT, "pred_kmedoids.npy"))
pred_gmm  = np.load(os.path.join(OUT, "pred_gmm.npy"))
pred_knn  = np.load(os.path.join(OUT, "pred_knn.npy"))
pred_unet = np.load(os.path.join(OUT, "u_net.npy"))

N = len(images)


def show_qualitative(idx):
    img = images[idx]
    gt  = masks[idx]
    kmed = pred_kmed[idx]
    gmm  = pred_gmm[idx]
    knn  = pred_knn[idx]
    unet = pred_unet[idx]

    plt.figure(figsize=(15,10))

    # ----------------- Row 1: Original + Ground Truth -----------------
    plt.subplot(2,3,1)
    plt.imshow(img)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2,3,2)
    plt.imshow(img)
    plt.imshow(gt, cmap="jet", alpha=0.4)
    plt.title("Ground Truth Mask")
    plt.axis("off")

    # ----------------- Row 1: U-Net -----------------
    plt.subplot(2,3,3)
    plt.imshow(img)
    plt.imshow(unet, cmap="jet", alpha=0.4)
    plt.title("U-Net Prediction")
    plt.axis("off")

    # ----------------- Row 2: K-Medoids -----------------
    plt.subplot(2,3,4)
    plt.imshow(img)
    plt.imshow(kmed, cmap="jet", alpha=0.4)
    plt.title("K-Medoids")
    plt.axis("off")

    # ----------------- Row 2: GMM -----------------
    plt.subplot(2,3,5)
    plt.imshow(img)
    plt.imshow(gmm, cmap="jet", alpha=0.4)
    plt.title("GMM")
    plt.axis("off")

    # ----------------- Row 2: KNN -----------------
    plt.subplot(2,3,6)
    plt.imshow(img)
    plt.imshow(knn, cmap="jet", alpha=0.4)
    plt.title("KNN Classifier")
    plt.axis("off")

    plt.subplots_adjust(top=0.92, hspace=0.25)
    plt.show()


# ---------------- MAIN ----------------
while True:
    try:
        idx = int(input(f"Pilih index citra (0–{N-1}): "))
        if 0 <= idx < N:
            show_qualitative(idx)
        else:
            print("Index di luar range!")
    except KeyboardInterrupt:
        print("\nKeluar viewer.")
        break
    except:
        print("Input tidak valid!")