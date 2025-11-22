import os
from glob import glob
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import pickle

DATA_DIR = "./data"
IMG_DIR = os.path.join(DATA_DIR, "image")
MASK_DIR = os.path.join(DATA_DIR, "mask")
OUT_DIR = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = (256, 256)

def load_image(path):
    img = Image.open(path).convert('RGB')
    img = img.resize(IMG_SIZE)
    return np.array(img)

def load_mask(path):
    m = Image.open(path).convert('L')
    m = m.resize(IMG_SIZE)
    m = np.array(m)
    return (m > 127).astype('uint8')

image_paths = sorted(glob(os.path.join(IMG_DIR, '*')))
mask_paths = sorted(glob(os.path.join(MASK_DIR, '*')))

pairs = []
for ip in image_paths:
    name = os.path.splitext(os.path.basename(ip))[0]
    for mp in mask_paths:
        if name == os.path.splitext(os.path.basename(mp))[0]:
            pairs.append((ip, mp))
            break

pairs = pairs[:10]

images = []
masks = []
for ip, mp in pairs:
    images.append(load_image(ip))
    masks.append(load_mask(mp))

images = np.stack(images)
masks = np.stack(masks)

np.savez_compressed(os.path.join(OUT_DIR, 'flood_data.npz'), images=images, masks=masks)
print("Saved flood_data.npz")