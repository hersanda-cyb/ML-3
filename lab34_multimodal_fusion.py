"""
Lab 3.4 - Simple Multimodal Fusion: Image + Metadata
Module 3: Multimodal Learning, Signal Processing, and Audio
PADL Undergraduate Machine Learning Practicum

Task: Classify CIFAR-10 images using both image features AND scalar metadata
Models:
  - Image-Only baseline
  - Multimodal (Image + Synthetic Metadata) - Late Fusion
  - Multimodal (Image + Real Brightness Metadata) - Late Fusion

Run: python lab34_multimodal_fusion.py
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import time

from utils import get_device, set_seed

os.makedirs("outputs", exist_ok=True)
DEVICE = get_device()
EPOCHS = 10
BATCH_SIZE = 64
LR = 1e-3
NUM_CLASSES = 10
CIFAR_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                 'dog', 'frog', 'horse', 'ship', 'truck']

print(f"Using device: {DEVICE}")

# ============================================================
# STEP 1: Dataset with Metadata
# ============================================================
class CIFAR10WithMeta(Dataset):
    """
    CIFAR-10 with two types of metadata:
      - synthetic: class_index / 9 + noise. Dibuat DARI LABEL, jadi ini bocoran jawaban.
        Gunanya hanya sebagai batas atas: seberapa jauh fusion bisa membantu kalau
        metadatanya sangat informatif.
      - brightness: actual mean pixel brightness of the image (real feature)
    """
    def __init__(self, root, train=True, transform=None):
        self.base = datasets.CIFAR10(root=root, train=train,
                                     download=True, transform=transform)
        np.random.seed(0 if train else 1)
        n = len(self.base)

        # Synthetic metadata: correlated with label + noise
        self.meta_synthetic = np.array([
            self.base.targets[i] / 9.0 + np.random.randn() * 0.1
            for i in range(n)
        ], dtype=np.float32)

        # Real metadata: precompute brightness from raw images
        print(f"Computing brightness metadata for {'train' if train else 'val'} set...")
        self.meta_brightness = self.base.data.mean(axis=(1, 2, 3)).astype(np.float32) / 255.0
        print(f"  Done. Brightness range: [{self.meta_brightness.min():.3f}, {self.meta_brightness.max():.3f}]")

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]
        meta_syn = torch.tensor([self.meta_synthetic[idx]])      # shape (1,)
        meta_bright = torch.tensor([self.meta_brightness[idx]])  # shape (1,)
        return img, meta_syn, meta_bright, label


# ============================================================
# STEP 2: Models
# ============================================================
def make_cnn_encoder():
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()
    )  # output: (B, 64)


class ImageOnlyModel(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.cnn = make_cnn_encoder()
        self.head = nn.Linear(64, num_classes)

    def forward(self, img, meta=None):
        return self.head(self.cnn(img))


class MultimodalModel(nn.Module):
    """
    Late fusion: encode image and metadata separately,
    then concatenate and classify.
    """
    def __init__(self, meta_dim=1, num_classes=NUM_CLASSES):
        super().__init__()
        self.img_encoder = make_cnn_encoder()     # output: (B, 64)
        self.meta_encoder = nn.Sequential(
            nn.Linear(meta_dim, 16), nn.ReLU(),
            nn.Linear(16, 16)
        )                                          # output: (B, 16)
        self.fusion_head = nn.Sequential(
            nn.Linear(64 + 16, 64), nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, img, meta):
        img_feat = self.img_encoder(img)           # (B, 64)
        meta_feat = self.meta_encoder(meta)        # (B, 16)
        fused = torch.cat([img_feat, meta_feat], dim=1)  # (B, 80)
        return self.fusion_head(fused)


# ============================================================
# STEP 3: Training & Evaluation
# ============================================================
def train_and_eval(model, train_loader, val_loader, name, meta_type="none", epochs=EPOCHS):
    """
    meta_type: 'none', 'synthetic', 'brightness'
    """
    model = model.to(DEVICE)
    torch.manual_seed(42)  # urutan batch sama untuk semua eksperimen
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    history = {"train_acc": [], "val_acc": []}
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        correct, total = 0, 0
        for batch in train_loader:
            img, meta_syn, meta_bright, label = batch
            img, label = img.to(DEVICE), label.to(DEVICE)

            if meta_type == "synthetic":
                meta = meta_syn.to(DEVICE)
            elif meta_type == "brightness":
                meta = meta_bright.to(DEVICE)
            else:
                meta = None

            opt.zero_grad()
            out = model(img, meta)
            loss = criterion(out, label)
            loss.backward()
            opt.step()
            correct += (out.argmax(1) == label).sum().item()
            total += label.size(0)

        # Evaluate
        model.eval()
        val_correct, val_total = 0, 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                img, meta_syn, meta_bright, label = batch
                img, label = img.to(DEVICE), label.to(DEVICE)
                if meta_type == "synthetic":
                    meta = meta_syn.to(DEVICE)
                elif meta_type == "brightness":
                    meta = meta_bright.to(DEVICE)
                else:
                    meta = None
                preds = model(img, meta).argmax(1)
                val_correct += (preds == label).sum().item()
                val_total += label.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(label.cpu().numpy())

        train_acc = correct / total
        val_acc = val_correct / val_total
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if epoch % 2 == 0:
            print(f"[{name}] Epoch {epoch:3d} | Train: {train_acc:.4f} | Val: {val_acc:.4f}")

    elapsed = time.time() - start
    print(f"[{name}] Training time: {elapsed:.1f}s | Final Val Acc: {val_acc:.4f}")
    return val_acc, history, all_preds, all_labels


def per_class_accuracy(labels, preds, class_names):
    """Compute per-class accuracy."""
    labels = np.array(labels)
    preds = np.array(preds)
    accs = {}
    for i, name in enumerate(class_names):
        mask = labels == i
        if mask.sum() > 0:
            accs[name] = (preds[mask] == labels[mask]).mean()
        else:
            accs[name] = 0.0
    return accs


# ============================================================
# STEP 4: Run Experiment
# ============================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

print("\nLoading CIFAR-10...")
train_ds = CIFAR10WithMeta("./data", train=True, transform=transform)
val_ds = CIFAR10WithMeta("./data", train=False, transform=transform)

# Demo: use subset for speed
LIMIT = 5000
VAL_LIMIT = 1000
indices_tr = list(range(min(LIMIT, len(train_ds))))
indices_val = list(range(min(VAL_LIMIT, len(val_ds))))

from torch.utils.data import Subset
train_sub = Subset(train_ds, indices_tr)
val_sub = Subset(val_ds, indices_val)
print(f"[Demo] Using {len(train_sub)} train / {len(val_sub)} val samples")

train_loader = DataLoader(train_sub, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_sub, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ---- Image-only ----
print("\n" + "="*60)
print("Experiment 1: Image-Only Baseline")
print("="*60)
set_seed(42)
img_model = ImageOnlyModel()
img_acc, img_hist, img_preds, img_labels = train_and_eval(
    img_model, train_loader, val_loader, "Image-Only", meta_type="none")

# ---- Multimodal (synthetic) ----
print("\n" + "="*60)
print("Experiment 2: Multimodal - Image + Synthetic Metadata")
print("="*60)
set_seed(42)
mm_syn_model = MultimodalModel()
mm_syn_acc, mm_syn_hist, mm_syn_preds, mm_syn_labels = train_and_eval(
    mm_syn_model, train_loader, val_loader, "MM-Synthetic", meta_type="synthetic")

# ---- Multimodal (brightness) ----
print("\n" + "="*60)
print("Experiment 3: Multimodal - Image + Real Brightness")
print("="*60)
set_seed(42)
mm_bright_model = MultimodalModel()
mm_bright_acc, mm_bright_hist, mm_bright_preds, mm_bright_labels = train_and_eval(
    mm_bright_model, train_loader, val_loader, "MM-Brightness", meta_type="brightness")

# ============================================================
# STEP 5: Results & Analysis
# ============================================================
print("\n" + "="*65)
print("RESULTS COMPARISON")
print("="*65)
print(f"{'Model':<35} {'Val Accuracy':>12}")
print("-"*50)
print(f"{'Image-Only':<35} {img_acc:>12.4f}")
print(f"{'Multimodal (Synthetic Meta)':<35} {mm_syn_acc:>12.4f}")
print(f"{'Multimodal (Real Brightness)':<35} {mm_bright_acc:>12.4f}")
print("="*65)
print(f"\nSynthetic meta improvement: {(mm_syn_acc - img_acc)*100:+.2f} poin")
print(f"Brightness meta improvement: {(mm_bright_acc - img_acc)*100:+.2f} poin")

# Per-class accuracy
per_class_img = per_class_accuracy(img_labels, img_preds, CIFAR_CLASSES)
per_class_mm = per_class_accuracy(mm_syn_labels, mm_syn_preds, CIFAR_CLASSES)

print("\nPer-Class Accuracy (Image-Only vs Multimodal-Synthetic):")
print(f"{'Class':<15} {'Image-Only':>12} {'Multimodal':>12} {'Delta':>8}")
print("-"*50)
for cls in CIFAR_CLASSES:
    delta = per_class_mm[cls] - per_class_img[cls]
    print(f"{cls:<15} {per_class_img[cls]:>12.3f} {per_class_mm[cls]:>12.3f} {delta:>+8.3f}")

# ============================================================
# PLOTS
# ============================================================

# Bar chart: accuracy comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

model_names = ["Image\nOnly", "MM Synthetic\n(bocoran label)", "MM\nBrightness"]
accs = [img_acc, mm_syn_acc, mm_bright_acc]
bar_colors = ["steelblue", "coral", "mediumseagreen"]
bars = axes[0].bar(model_names, accs, color=bar_colors, edgecolor='black', width=0.5)
axes[0].set_ylabel("Validation Accuracy")
axes[0].set_ylim(0, min(1.0, max(accs) + 0.1))
axes[0].set_title("Model Accuracy Comparison")
axes[0].grid(True, axis='y', alpha=0.3)
for bar, val in zip(bars, accs):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{val:.4f}", ha='center', fontsize=10, fontweight='bold')

# Per-class comparison
x = np.arange(len(CIFAR_CLASSES))
w = 0.4
axes[1].bar(x - w/2, [per_class_img[c] for c in CIFAR_CLASSES],
            width=w, label="Image-Only", color="steelblue", edgecolor='black')
axes[1].bar(x + w/2, [per_class_mm[c] for c in CIFAR_CLASSES],
            width=w, label="MM-Synthetic", color="coral", edgecolor='black')
axes[1].set_xticks(x)
axes[1].set_xticklabels(CIFAR_CLASSES, rotation=45, ha='right', fontsize=8)
axes[1].set_ylabel("Per-Class Accuracy")
axes[1].set_title("Per-Class Accuracy: Image-Only vs Multimodal")
axes[1].legend()
axes[1].grid(True, axis='y', alpha=0.3)

plt.suptitle("Lab 3.4 - Multimodal Fusion Analysis", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("outputs/lab34_accuracy_comparison.png", dpi=150)
print("\nSaved: outputs/lab34_accuracy_comparison.png")
plt.close()

# Training curves
fig, ax = plt.subplots(figsize=(10, 5))
epochs_range = range(1, EPOCHS + 1)
ax.plot(epochs_range, img_hist["val_acc"], label="Image-Only", color="steelblue", linewidth=2)
ax.plot(epochs_range, mm_syn_hist["val_acc"], label="MM-Synthetic", color="coral", linewidth=2)
ax.plot(epochs_range, mm_bright_hist["val_acc"], label="MM-Brightness", color="mediumseagreen", linewidth=2)
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Accuracy")
ax.set_title("Validation Accuracy Over Training")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/lab34_training_curves.png", dpi=150)
print("Saved: outputs/lab34_training_curves.png")
plt.close()

bright_gain = (mm_bright_acc - img_acc) * 100
print("\nReflection:")
print(f"- Metadata sintetis mengubah akurasi {(mm_syn_acc - img_acc)*100:+.1f} poin, tapi dibuat dari label.")
print("  Angka ini batas atas, bukan bukti bahwa fusion berguna di dunia nyata.")
print(f"- Kecerahan asli mengubah akurasi {bright_gain:+.1f} poin.")
if abs(bright_gain) < 3:
    print(f"  Dengan {len(val_sub)} data validasi, selisih di bawah 3 poin masih dalam batas kebetulan.")
print("- Jadi kualitas metadata lebih menentukan daripada cara menggabungkannya.\n")

print("Lab 3.4 DONE. Outputs saved to outputs/")
