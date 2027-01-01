"""
Lab 3.1 - Audio Classification: CNN vs. Transformer
Module 3: Multimodal Learning, Signal Processing, and Audio
PADL Undergraduate Machine Learning Practicum

Dataset: SpeechCommands (10 keywords) via torchaudio
Models:
  - Model A: Small 2D-CNN
  - Model B: Tiny Transformer Encoder

Run: python lab31_audio_classification.py
"""

import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import DataLoader
from torchaudio.datasets import SPEECHCOMMANDS
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
import os
import random

from utils import get_device, load_audio, set_seed

# ============================================================
# HYPERPARAMETERS
# ============================================================
SAMPLE_RATE = 16000
N_MELS = 80
N_FFT = 400
HOP_LENGTH = 160      # 10 ms hop at 16 kHz => ~101 frames per 1s
MAX_LEN = 101
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3
SEED = 42
TRAIN_PER_CLASS = 500   # set None untuk memakai semua data
VAL_PER_CLASS = 100
DEVICE = get_device()
CLASSES = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']

print(f"Using device: {DEVICE}")
print(f"Classes: {CLASSES}\n")

# ============================================================
# TRANSFORMS
# ============================================================
mel_transform = T.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS
)
to_db = T.AmplitudeToDB()


def preprocess(waveform, sr):
    """Convert raw waveform to Mel-spectrogram (1, N_MELS, T)."""
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
    # Pad or trim to exactly 1 second
    target_len = SAMPLE_RATE
    if waveform.shape[-1] < target_len:
        waveform = torch.nn.functional.pad(waveform, (0, target_len - waveform.shape[-1]))
    else:
        waveform = waveform[..., :target_len]
    mel = to_db(mel_transform(waveform))  # (1, N_MELS, T)
    mel = (mel + 20) / 40                 # dB -> kira-kira [-2, 2], training lebih stabil
    return mel  # (1, 80, 101)


# ============================================================
# DATASET
# ============================================================
class SpeechCommandsSubset(torch.utils.data.Dataset):
    """SpeechCommands dengan 10 kelas target dan jumlah sampel seimbang per kelas.

    File di SpeechCommands diurutkan per kata. Mengambil N data pertama berarti
    hanya mendapat satu kata, jadi sampel harus diambil acak dari tiap kelas.
    """

    def __init__(self, root, subset="training", per_class=None, seed=SEED):
        print(f"Loading SpeechCommands ({subset})...")
        # Membuat folder root (./data) secara otomatis jika belum ada
        os.makedirs(root, exist_ok=True)
        
        self.dataset = SPEECHCOMMANDS(root=root, download=True, subset=subset)
        self.class_to_idx = {c: i for i, c in enumerate(CLASSES)}
        by_class = {c: [] for c in CLASSES}
        for i in range(len(self.dataset)):
            label = self.dataset.get_metadata(i)[2]   # tanpa membaca audionya
            if label in by_class:
                by_class[label].append(i)

        rng = random.Random(seed)
        self.indices = []
        for c in CLASSES:
            idx = by_class[c]
            self.indices += idx if per_class is None else rng.sample(idx, min(per_class, len(idx)))
        self.cache = {}   # mel-spectrogram disimpan supaya epoch berikutnya cepat
        print(f"  {len(self.indices)} samples, {len(CLASSES)} kelas ({subset})")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        if idx not in self.cache:
            relpath, _, label, *_ = self.dataset.get_metadata(self.indices[idx])
            waveform, sr = load_audio(os.path.join(self.dataset._archive, relpath))
            self.cache[idx] = (preprocess(waveform, sr), self.class_to_idx[label])
        return self.cache[idx]


# ============================================================
# MODEL A: Small 2D-CNN
# ============================================================
class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                          # (32, 40, 50)
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                          # (64, 20, 25)
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))              # (128, 1, 1)
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x).squeeze(-1).squeeze(-1)  # (B, 128)
        return self.classifier(x)


# ============================================================
# MODEL B: Tiny Transformer Encoder
# ============================================================
class TinyAudioTransformer(nn.Module):
    def __init__(self, n_mels=80, d_model=128, nhead=4,
                 num_layers=2, num_classes=10, max_len=101):
        super().__init__()
        self.input_proj = nn.Linear(n_mels, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=256, dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):
        # x: (B, 1, N_MELS, T) -> (B, T, N_MELS)
        x = x.squeeze(1).permute(0, 2, 1)
        B, T, _ = x.shape
        x = self.input_proj(x)                          # (B, T, d_model)
        pos = torch.arange(T, device=x.device)
        x = x + self.pos_emb(pos).unsqueeze(0)         # add positional encoding
        x = self.transformer(x)                         # (B, T, d_model)
        x = x.mean(dim=1)                               # global average pool
        return self.classifier(x)


# ============================================================
# TRAINING & EVALUATION
# ============================================================
def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(model, train_loader, val_loader, epochs=EPOCHS):
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # Learning rate turun perlahan ke 0 supaya akurasi validasi di akhir stabil
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    model.to(DEVICE)

    history = {"train_loss": [], "train_acc": [], "val_acc": []}
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for mel, label in train_loader:
            mel, label = mel.to(DEVICE), label.to(DEVICE)
            optimizer.zero_grad()
            out = model(mel)
            loss = criterion(out, label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (out.argmax(1) == label).sum().item()
            total += label.size(0)

        scheduler.step()
        val_acc, _, _ = evaluate(model, val_loader)
        train_acc = correct / total
        avg_loss = total_loss / len(train_loader)

        history["train_loss"].append(avg_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f} "
                  f"| Train Acc: {train_acc:.3f} | Val Acc: {val_acc:.3f}")

    elapsed = time.time() - start
    print(f"Training time: {elapsed:.1f}s")
    return elapsed, history


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for mel, label in loader:
            mel, label = mel.to(DEVICE), label.to(DEVICE)
            preds = model(mel).argmax(1)
            correct += (preds == label).sum().item()
            total += label.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
    return correct / total, all_preds, all_labels


def plot_confusion_matrix(labels, preds, class_names, title, save_path):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(labels, preds, labels=range(len(class_names)))
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(class_names)),
           yticks=np.arange(len(class_names)),
           xticklabels=class_names, yticklabels=class_names,
           ylabel='True label', xlabel='Predicted label', title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")
    plt.close()


def plot_training_curves(cnn_hist, trans_hist, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(cnn_hist["train_loss"], label="CNN", color="steelblue")
    axes[0].plot(trans_hist["train_loss"], label="Transformer", color="coral")
    axes[0].set(title="Training Loss", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()

    axes[1].plot(cnn_hist["train_acc"], label="CNN", color="steelblue")
    axes[1].plot(trans_hist["train_acc"], label="Transformer", color="coral")
    axes[1].set(title="Training Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].legend()

    axes[2].plot(cnn_hist["val_acc"], label="CNN", color="steelblue")
    axes[2].plot(trans_hist["val_acc"], label="Transformer", color="coral")
    axes[2].set(title="Validation Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[2].legend()

    plt.suptitle("Lab 3.1 - CNN vs Transformer Training Curves", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")
    plt.close()


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    set_seed(SEED)
    os.makedirs("outputs", exist_ok=True)

    train_ds = SpeechCommandsSubset("./data", "training", per_class=TRAIN_PER_CLASS)
    val_ds = SpeechCommandsSubset("./data", "validation", per_class=VAL_PER_CLASS)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Initialize models
    cnn_model = SmallCNN()
    trans_model = TinyAudioTransformer()

    print(f"\nCNN params:         {count_params(cnn_model):,}")
    print(f"Transformer params: {count_params(trans_model):,}")

    # Train CNN
    print("\n" + "="*50)
    print("Training Model A: Small 2D-CNN")
    print("="*50)
    cnn_time, cnn_hist = train_model(cnn_model, train_loader, val_loader)
    cnn_acc, cnn_preds, cnn_labels = evaluate(cnn_model, val_loader)

    # Train Transformer
    print("\n" + "="*50)
    print("Training Model B: Tiny Transformer Encoder")
    print("="*50)
    trans_time, trans_hist = train_model(trans_model, train_loader, val_loader)
    trans_acc, trans_preds, trans_labels = evaluate(trans_model, val_loader)

    # ---- RESULTS TABLE ----
    print("\n" + "="*60)
    print("RESULTS COMPARISON TABLE")
    print("="*60)
    print(f"{'Model':<25} {'Val Acc':>10} {'Train Time':>12} {'Params':>12}")
    print("-"*60)
    print(f"{'Small 2D-CNN':<25} {cnn_acc:>10.4f} {cnn_time:>10.1f}s {count_params(cnn_model):>12,}")
    print(f"{'Tiny Transformer':<25} {trans_acc:>10.4f} {trans_time:>10.1f}s {count_params(trans_model):>12,}")
    print("="*60)

    winner = "CNN" if cnn_acc >= trans_acc else "Transformer"
    print(f"\nBetter model: {winner}")

    # ---- PLOTS ----
    plot_training_curves(cnn_hist, trans_hist, "outputs/lab31_training_curves.png")

    # Confusion matrix for the better model
    if cnn_acc >= trans_acc:
        plot_confusion_matrix(cnn_labels, cnn_preds, CLASSES,
                              "Confusion Matrix - CNN", "outputs/lab31_confusion_matrix.png")
    else:
        plot_confusion_matrix(trans_labels, trans_preds, CLASSES,
                              "Confusion Matrix - Transformer", "outputs/lab31_confusion_matrix.png")

    gap = abs(cnn_acc - trans_acc) * 100
    print("\nAnalysis:")
    print(f"- {winner} lebih akurat {gap:.1f} poin dengan {len(train_ds)} data latih.")
    print("- CNN menangkap pola LOKAL pada spectrogram (bentuk frekuensi di waktu yang berdekatan).")
    print("- Transformer menangkap hubungan GLOBAL di sepanjang ucapan, termasuk urutannya.")
    print("- CNN kecil ini memakai global average pooling, jadi urutan waktu sebagian besar hilang.")
    print("\nLab 3.1 DONE. Outputs saved to outputs/")
