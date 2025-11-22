# unet_pytorch.py
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

OUT = "./outputs"

# -------------------------------------------------------------
# DATASET LOADER
# -------------------------------------------------------------
class FloodDataset(Dataset):
    def __init__(self, images, masks):
        self.images = torch.tensor(images, dtype=torch.float32).permute(0,3,1,2) / 255.0
        self.masks = torch.tensor(masks, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.masks[idx]


# -------------------------------------------------------------
# U-NET MODEL (MINIMAL)
# -------------------------------------------------------------
def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.ReLU()
    )

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = conv_block(3, 16)
        self.p1 = nn.MaxPool2d(2)

        self.c2 = conv_block(16, 32)
        self.p2 = nn.MaxPool2d(2)

        self.c3 = conv_block(32, 64)
        self.p3 = nn.MaxPool2d(2)

        self.c4 = conv_block(64, 128)
        self.p4 = nn.MaxPool2d(2)

        self.bottleneck = conv_block(128, 256)

        self.up4 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dc4 = conv_block(256, 128)

        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dc3 = conv_block(128, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dc2 = conv_block(64, 32)

        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dc1 = conv_block(32, 16)

        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        c1 = self.c1(x)
        p1 = self.p1(c1)

        c2 = self.c2(p1)
        p2 = self.p2(c2)

        c3 = self.c3(p2)
        p3 = self.p3(c3)

        c4 = self.c4(p3)
        p4 = self.p4(c4)

        bn = self.bottleneck(p4)

        u4 = self.up4(bn)
        d4 = self.dc4(torch.cat([u4, c4], dim=1))

        u3 = self.up3(d4)
        d3 = self.dc3(torch.cat([u3, c3], dim=1))

        u2 = self.up2(d3)
        d2 = self.dc2(torch.cat([u2, c2], dim=1))

        u1 = self.up1(d2)
        d1 = self.dc1(torch.cat([u1, c1], dim=1))

        out = torch.sigmoid(self.out(d1))
        return out


# -------------------------------------------------------------
# LOAD DATA
# -------------------------------------------------------------
print("Loading flood_data.npz...")
data = np.load(os.path.join(OUT, "flood_data.npz"))
images = data["images"]
masks = data["masks"]

dataset = FloodDataset(images, masks)
loader = DataLoader(dataset, batch_size=2, shuffle=True)

# -------------------------------------------------------------
# TRAINING SETUP
# -------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

model = UNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.BCELoss()

EPOCHS = 10

# -------------------------------------------------------------
# TRAIN LOOP
# -------------------------------------------------------------
print("Starting training...")
for epoch in range(EPOCHS):
    total_loss = 0
    for img, mask in loader:
        img, mask = img.to(device), mask.to(device)

        pred = model(img)
        loss = loss_fn(pred, mask)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {total_loss/len(loader):.4f}")

torch.save(model.state_dict(), os.path.join(OUT, "unet_torch.pth"))
print("Model saved: outputs/unet_torch.pth")

# -------------------------------------------------------------
# INFERENCE
# -------------------------------------------------------------
print("Generating predictions...")

model.eval()
preds = []

with torch.no_grad():
    for img, _ in DataLoader(dataset, batch_size=1):
        img = img.to(device)
        p = model(img)[0,0].cpu().numpy()
        pred_bin = (p > 0.5).astype("uint8")
        preds.append(pred_bin)

preds = np.array(preds)
np.save(os.path.join(OUT, "u_net.npy"), preds)

print("Saved preds: outputs/u_net.npy")
print("Saved sample figure.")