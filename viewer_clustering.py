import numpy as np
import matplotlib.pyplot as plt
import os

OUT = "./outputs"

# Load data
data = np.load(os.path.join(OUT, "flood_data.npz"))
images = data["images"]
masks = data["masks"]

# Load predictions
pred_kmedoids = np.load(os.path.join(OUT, "pred_kmedoids.npy"))
pred_gmm = np.load(os.path.join(OUT, "pred_gmm.npy"))

n = len(images)

print(f"Loaded {n} images.")


def show_image(index):
    """Display original, mask, K-Medoids, and GMM result for one image."""
    img = images[index]
    mask = masks[index]
    km = pred_kmedoids[index]
    gmm = pred_gmm[index]

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 4, 1)
    plt.imshow(img)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.imshow(mask, cmap="gray")
    plt.title("Ground Truth Mask")
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.imshow(km, cmap="gray")
    plt.title("K-Medoids Result")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.imshow(gmm, cmap="gray")
    plt.title("GMM Result")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


# ---- MAIN ----
while True:
    try:
        i = int(input(f"Masukkan index gambar (0 - {n-1}): "))
        if 0 <= i < n:
            show_image(i)
        else:
            print("Index di luar batas!")
    except ValueError:
        print("Masukkan angka yang valid!")
    except KeyboardInterrupt:
        print("\nKeluar viewer.")
        break