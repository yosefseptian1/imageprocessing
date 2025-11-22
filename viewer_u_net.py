import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

OUT = "./outputs"

# Load data
print("Loading dataset & predictions...")
data = np.load(os.path.join(OUT, "flood_data.npz"))
images = data["images"]
masks = data["masks"]

pred_knn = np.load(os.path.join(OUT, "u_net.npy"))

n = images.shape[0]


def show_image(index):
    img = images[index]
    mask = masks[index]
    pred = pred_knn[index]

    plt.figure(figsize=(14, 7))

    # ---------------- Original ----------------
    plt.subplot(1, 3, 1)
    plt.imshow(img)
    plt.title(f"Original Image {index}")
    plt.axis("off")

    # ---------------- Ground Truth ----------------
    plt.subplot(1, 3, 2)
    plt.imshow(img)
    plt.imshow(mask, cmap="jet", alpha=0.4)
    plt.title("Ground Truth Mask")
    plt.axis("off")

    # ---------------- U-Net ----------------
    plt.subplot(1, 3, 3)
    plt.imshow(img)
    plt.imshow(pred, cmap="jet", alpha=0.4)
    plt.title("U-Net")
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