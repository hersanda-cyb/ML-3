"""
Lab 3.3 - Time-Series Forecasting: Baselines vs. Transformer
Module 3: Multimodal Learning, Signal Processing, and Audio
PADL Undergraduate Machine Learning Practicum

Models compared:
  - Naive (repeat last value)
  - Moving Average
  - 1D-CNN
  - Transformer Encoder

Run: python lab33_forecasting.py
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import time

from utils import get_device, set_seed

os.makedirs("outputs", exist_ok=True)
DEVICE = get_device()
print(f"Using device: {DEVICE}")

# ============================================================
# STEP 1: Generate Synthetic Time Series
# ============================================================
print("\n" + "="*60)
print("STEP 1: Generating Synthetic Time Series")
print("="*60)

set_seed(42)
T_total = 500
t = np.arange(T_total)
# Sine wave + linear trend + Gaussian noise
series = np.sin(2 * np.pi * t / 50) + 0.01 * t + np.random.randn(T_total) * 0.3
# Normalisasi hanya memakai statistik data latih, supaya informasi data validasi tidak bocor
n_train_points = int(0.8 * T_total)
series = (series - series[:n_train_points].mean()) / series[:n_train_points].std()

print(f"Series shape: {series.shape}")
print(f"Mean: {series.mean():.4f}, Std: {series.std():.4f}")

# Plot the series
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(t, series, color="steelblue", linewidth=1, label="Time Series")
ax.set_xlabel("Time Step")
ax.set_ylabel("Normalized Value")
ax.set_title("Synthetic Time Series: Sine + Trend + Noise")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/lab33_raw_series.png", dpi=150)
plt.close()
print("Saved: outputs/lab33_raw_series.png")

# ============================================================
# STEP 2: Create Sliding Window Dataset
# ============================================================
WINDOW = 50    # look-back window
HORIZON = 10   # forecast horizon


def make_dataset(series, window, horizon):
    X, Y = [], []
    for i in range(len(series) - window - horizon + 1):
        X.append(series[i: i + window])
        Y.append(series[i + window: i + window + horizon])
    X = torch.tensor(np.array(X), dtype=torch.float32).unsqueeze(-1)  # (N, W, 1)
    Y = torch.tensor(np.array(Y), dtype=torch.float32)                # (N, H)
    return X, Y


X, Y = make_dataset(series, WINDOW, HORIZON)
# Target latih berakhir sebelum titik n_train_points, target validasi dimulai sesudahnya
train_end = n_train_points - WINDOW - HORIZON + 1
val_start = n_train_points - WINDOW
X_train, Y_train = X[:train_end], Y[:train_end]
X_val, Y_val = X[val_start:], Y[val_start:]
print(f"\nDataset: {len(X)} total | {len(X_train)} train | {len(X_val)} val")
print(f"Input shape: {X_train.shape} | Target shape: {Y_train.shape}")

# ============================================================
# STEP 3: Baselines
# ============================================================
print("\n" + "="*60)
print("STEP 3: Baseline Models")
print("="*60)

# Naive: repeat last value
naive_pred = X_val[:, -1, 0].unsqueeze(1).expand(-1, HORIZON)
naive_mse = ((naive_pred - Y_val) ** 2).mean().item()
print(f"Naive (last value) MSE: {naive_mse:.4f}")

# Moving Average
def moving_avg_forecast(X_val, horizon, window=5):
    """Average of last `window` values, repeated for all horizon steps."""
    avg = X_val[:, -window:, 0].mean(dim=1, keepdim=True)
    return avg.expand(-1, horizon)

ma_pred = moving_avg_forecast(X_val, HORIZON, window=5)
ma_mse = ((ma_pred - Y_val) ** 2).mean().item()
print(f"Moving Average (k=5) MSE: {ma_mse:.4f}")

# ============================================================
# STEP 4: Model A – Small 1D-CNN
# ============================================================
class CNN1DForecaster(nn.Module):
    def __init__(self, window=WINDOW, horizon=HORIZON):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),   # (B, 64, 1)
            nn.Flatten(),
            nn.Linear(64, horizon)
        )

    def forward(self, x):
        # x: (B, W, 1) -> (B, 1, W) for Conv1d
        return self.net(x.permute(0, 2, 1))


# ============================================================
# STEP 5: Model B – Minimal Transformer Forecaster
# ============================================================
class TransformerForecaster(nn.Module):
    def __init__(self, d_model=64, nhead=4, num_layers=2,
                 window=WINDOW, horizon=HORIZON):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_emb = nn.Embedding(window, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=128, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x):
        # x: (B, W, 1)
        B, W, _ = x.shape
        x = self.input_proj(x)                               # (B, W, d_model)
        pos = torch.arange(W, device=x.device)
        x = x + self.pos_emb(pos).unsqueeze(0)
        x = self.encoder(x)                                  # (B, W, d_model)
        x = x[:, -1, :]                                      # use last token
        return self.head(x)                                  # (B, horizon)


# ============================================================
# STEP 6: Training utility
# ============================================================
def train_forecaster(model, X_tr, Y_tr, X_val, Y_val, epochs=80, name="Model"):
    model = model.to(DEVICE)
    X_tr, Y_tr = X_tr.to(DEVICE), Y_tr.to(DEVICE)
    X_val_d, Y_val_d = X_val.to(DEVICE), Y_val.to(DEVICE)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.5)
    loss_fn = nn.MSELoss()

    train_losses, val_losses = [], []
    start = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        pred = model(X_tr)
        loss = loss_fn(pred, Y_tr)
        loss.backward()
        opt.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val_d), Y_val_d).item()

        train_losses.append(loss.item())
        val_losses.append(val_loss)

        if ep % 20 == 0:
            print(f"[{name}] Epoch {ep:3d} | Train MSE: {loss.item():.4f} | Val MSE: {val_loss:.4f}")

    elapsed = time.time() - start
    print(f"[{name}] Training time: {elapsed:.1f}s")

    model.eval()
    with torch.no_grad():
        final_mse = loss_fn(model(X_val_d), Y_val_d).item()
    return final_mse, train_losses, val_losses


print("\n" + "="*60)
print("STEP 6: Training Models")
print("="*60)

cnn_model = CNN1DForecaster()
trans_model = TransformerForecaster()

print(f"\n1D-CNN params:         {sum(p.numel() for p in cnn_model.parameters()):,}")
print(f"Transformer params:    {sum(p.numel() for p in trans_model.parameters()):,}")

set_seed(42)
print("\n--- Training 1D-CNN ---")
cnn_mse, cnn_train_loss, cnn_val_loss = train_forecaster(
    cnn_model, X_train, Y_train, X_val, Y_val, epochs=80, name="1D-CNN")

print("\n--- Training Transformer ---")
trans_mse, trans_train_loss, trans_val_loss = train_forecaster(
    trans_model, X_train, Y_train, X_val, Y_val, epochs=80, name="Transformer")

# ============================================================
# STEP 7: Results
# ============================================================
print("\n" + "="*60)
print("FINAL VALIDATION MSE COMPARISON")
print("="*60)
print(f"{'Model':<25} {'Val MSE':>10}")
print("-"*40)
print(f"{'Naive':<25} {naive_mse:>10.4f}")
print(f"{'Moving Average (k=5)':<25} {ma_mse:>10.4f}")
print(f"{'1D-CNN':<25} {cnn_mse:>10.4f}")
print(f"{'Transformer':<25} {trans_mse:>10.4f}")
print("="*60)

best = min([("Naive", naive_mse), ("MA", ma_mse), ("CNN", cnn_mse), ("Transformer", trans_mse)],
           key=lambda x: x[1])
print(f"\nBest model: {best[0]} (MSE={best[1]:.4f})")

# ============================================================
# PLOTS
# ============================================================

# Bar chart: MSE comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

models_names = ["Naive", "Mov. Avg.", "1D-CNN", "Transformer"]
mse_vals = [naive_mse, ma_mse, cnn_mse, trans_mse]
bar_colors = ["gray", "lightblue", "steelblue", "coral"]
bars = axes[0].bar(models_names, mse_vals, color=bar_colors, edgecolor='black')
axes[0].set_ylabel("Validation MSE (lower is better)")
axes[0].set_title("Lab 3.3 - Model Comparison: Validation MSE")
for bar, val in zip(bars, mse_vals):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                 f"{val:.4f}", ha='center', fontsize=10, fontweight='bold')

# Training loss curves
axes[1].plot(cnn_train_loss, label="CNN (train)", color="steelblue", alpha=0.7)
axes[1].plot(cnn_val_loss, label="CNN (val)", color="steelblue", linestyle='--')
axes[1].plot(trans_train_loss, label="Transformer (train)", color="coral", alpha=0.7)
axes[1].plot(trans_val_loss, label="Transformer (val)", color="coral", linestyle='--')
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("MSE Loss")
axes[1].set_title("Training & Validation Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/lab33_mse_comparison.png", dpi=150)
print("\nSaved: outputs/lab33_mse_comparison.png")
plt.close()

# Forecast vs Actual (best model)
# Plot prediksi model neural terbaik
best_model = cnn_model if cnn_mse <= trans_mse else trans_model
best_model.eval()
with torch.no_grad():
    sample_input = X_val[:5].to(DEVICE)
    preds = best_model(sample_input).cpu().numpy()
actuals = Y_val[:5].numpy()
inputs_np = X_val[:5, :, 0].numpy()

fig, axes = plt.subplots(5, 1, figsize=(12, 14))
best_name = "1D-CNN" if cnn_mse <= trans_mse else "Transformer"
for i in range(5):
    # Plot history
    history_t = np.arange(-WINDOW, 0)
    future_t = np.arange(0, HORIZON)
    axes[i].plot(history_t, inputs_np[i], color="steelblue", label="History", linewidth=1.5)
    axes[i].plot(future_t, actuals[i], color="green", label="Actual", linewidth=2, linestyle='--')
    axes[i].plot(future_t, preds[i], color="coral", label=f"Pred ({best_name})", linewidth=2)
    axes[i].axvline(x=0, color='black', linestyle=':', alpha=0.5, label="Forecast start")
    axes[i].set_ylabel("Value")
    axes[i].legend(fontsize=8)
    axes[i].grid(True, alpha=0.3)
    axes[i].set_title(f"Sample {i+1}")

axes[-1].set_xlabel("Time Step (relative to forecast start)")
plt.suptitle(f"Lab 3.3 - Actual vs Predicted ({best_name})", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("outputs/lab33_forecast_vs_actual.png", dpi=150)
print("Saved: outputs/lab33_forecast_vs_actual.png")
plt.close()

ranking = sorted([("Naive", naive_mse), ("Moving Average", ma_mse),
                  ("1D-CNN", cnn_mse), ("Transformer", trans_mse)], key=lambda x: x[1])
print("\nAnalysis:")
print("- Urutan dari MSE terkecil: " + " < ".join(f"{n} ({m:.3f})" for n, m in ranking))
for name, mse in [("1D-CNN", cnn_mse), ("Transformer", trans_mse)]:
    change = (1 - mse / naive_mse) * 100
    print(f"- {name} {'lebih baik' if change > 0 else 'lebih buruk'} {abs(change):.0f}% dari baseline naive.")
print("- 1D-CNN memakai global average pooling, jadi informasi posisi waktunya hilang.")
print("- Hasil ini dari satu deret sintetis, jadi belum bisa digeneralisasi ke data nyata.")
print("  Zeng et al. (2023) menunjukkan model linear sederhana sering mengungguli Transformer.\n")

print("Lab 3.3 DONE. Outputs saved to outputs/")
