"""
Lab 3.5 - Voice Cloning: Clone Your Own Voice with Qwen3-TTS
Module 3: Multimodal Learning, Signal Processing, and Audio
PADL Undergraduate Machine Learning Practicum

NOTE: Full Qwen3-TTS requires ~5GB+ GPU RAM.
This script:
  1. Prepares and inspects your reference audio (my_speech.wav)
  2. Demonstrates the voice cloning pipeline structure
  3. Runs a lightweight TTS demo using gTTS (no GPU needed) to show the concept
  4. Untuk kloning suara dengan Qwen3-TTS, jalankan lab35_qwen_tts_full.py

Run: python lab35_voice_cloning.py
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import soundfile as sf
import torchaudio.transforms as T

from utils import load_audio

os.makedirs("outputs", exist_ok=True)
os.makedirs("references", exist_ok=True)

AUDIO_FILE = "my_speech_16k.wav"   # 16kHz mono version of your speech

# ============================================================
# STEP 1: Inspect & Visualize Reference Audio
# ============================================================
print("=" * 60)
print("STEP 1: Inspecting Reference Audio")
print("=" * 60)

waveform, sr = load_audio(AUDIO_FILE)
print(f"File:     {AUDIO_FILE}")
print(f"Sample rate: {sr} Hz")
print(f"Channels:    {waveform.shape[0]}")
print(f"Samples:     {waveform.shape[1]}")
print(f"Duration:    {waveform.shape[1] / sr:.2f} seconds")

# Convert to mono if needed
if waveform.shape[0] > 1:
    waveform = waveform.mean(dim=0, keepdim=True)
    print("Converted to mono.")

# ============================================================
# STEP 2: Extract 3s and 10s clips as reference audio variants
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Extracting Reference Clips (3s and 10s)")
print("=" * 60)

for clip_len in [3, 10]:
    n_samples = min(clip_len * sr, waveform.shape[1])
    clip = waveform[:, :n_samples]
    save_path = f"references/reference_{clip_len}s.wav"
    sf.write(save_path, clip.squeeze(0).numpy(), sr)
    print(f"Saved {clip_len}s reference: {save_path} (durasi asli {n_samples / sr:.1f}s)")
    if n_samples < clip_len * sr:
        print(f"  ⚠️  Rekaman lebih pendek dari {clip_len} detik, jadi klip ini tidak penuh.")

# Also save full clip as main reference
sf.write("references/my_reference.wav", waveform.squeeze(0).numpy(), sr)
print(f"Saved full reference: references/my_reference.wav ({waveform.shape[1]/sr:.2f}s)")

# ============================================================
# STEP 3: Visualize Waveform & Mel-Spectrogram of Reference
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Visualizing Reference Audio")
print("=" * 60)

mel_transform = T.MelSpectrogram(sample_rate=sr, n_fft=400, hop_length=160, n_mels=80)
to_db = T.AmplitudeToDB()

# Use 10s clip for visualization
clip_10s, _ = load_audio("references/reference_10s.wav")
mel_10s = to_db(mel_transform(clip_10s)).squeeze(0).numpy()
waveform_np = clip_10s.squeeze(0).numpy()
dur_10 = len(waveform_np) / sr   # durasi asli, bisa kurang dari 10 detik
t = np.arange(len(waveform_np)) / sr

fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# 3s waveform
clip_3s, _ = load_audio("references/reference_3s.wav")
dur_3 = clip_3s.shape[1] / sr
t3 = np.arange(clip_3s.shape[1]) / sr
axes[0, 0].plot(t3, clip_3s.squeeze(0).numpy(), color='steelblue', linewidth=0.7)
axes[0, 0].set_title(f"Reference Audio: {dur_3:.1f} seconds")
axes[0, 0].set_xlabel("Time (s)")
axes[0, 0].set_ylabel("Amplitude")
axes[0, 0].grid(True, alpha=0.3)

# 10s waveform
axes[0, 1].plot(t, waveform_np, color='coral', linewidth=0.5)
axes[0, 1].set_title(f"Reference Audio: {dur_10:.1f} seconds")
axes[0, 1].set_xlabel("Time (s)")
axes[0, 1].set_ylabel("Amplitude")
axes[0, 1].grid(True, alpha=0.3)

# Mel-spectrogram of 3s
mel_3s = to_db(mel_transform(clip_3s)).squeeze(0).numpy()
img1 = axes[1, 0].imshow(mel_3s, aspect='auto', origin='lower',
                          cmap='viridis', extent=[0, dur_3, 0, 80])
plt.colorbar(img1, ax=axes[1, 0], label='dB')
axes[1, 0].set_title(f"Mel-Spectrogram: {dur_3:.1f}s Reference")
axes[1, 0].set_xlabel("Time (s)")
axes[1, 0].set_ylabel("Mel Bins")

# Mel-spectrogram of 10s
img2 = axes[1, 1].imshow(mel_10s, aspect='auto', origin='lower',
                          cmap='viridis', extent=[0, dur_10, 0, 80])
plt.colorbar(img2, ax=axes[1, 1], label='dB')
axes[1, 1].set_title(f"Mel-Spectrogram: {dur_10:.1f}s Reference")
axes[1, 1].set_xlabel("Time (s)")
axes[1, 1].set_ylabel("Mel Bins")

plt.suptitle("Lab 3.5 - Voice Reference Audio Analysis", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("outputs/lab35_reference_audio.png", dpi=150)
print("Saved: outputs/lab35_reference_audio.png")
plt.close()

# ============================================================
# STEP 4: Lightweight TTS Demo (gTTS) — No GPU needed
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Lightweight TTS Demo (gTTS)")
print("=" * 60)

try:
    from gtts import gTTS
    HAS_GTTS = True
    print("gTTS available.")
except ImportError:
    HAS_GTTS = False
    print("gTTS belum terpasang, demo dilewati. Pasang dengan: pip install gTTS")

TEXTS = [
    "Hello, my name is a student in the Machine Learning Practicum.",
    "Deep learning is the study of neural networks with many layers.",
    "Selamat datang di praktikum machine learning!",
]

if HAS_GTTS:
    try:
        for i, text in enumerate(TEXTS):
            lang = "id" if "Selamat" in text else "en"
            tts = gTTS(text=text, lang=lang, slow=False)
            out_path = f"outputs/lab35_tts_sample_{i+1}.mp3"
            tts.save(out_path)
            print(f"  Saved: {out_path} | '{text[:50]}...' [{lang}]")
        print("\ngTTS synthesis complete. Files saved as .mp3 in outputs/")
    except Exception as e:
        print(f"  gTTS error (network needed): {e}")
        print("  Note: gTTS requires internet. Run in environment with internet access.")

# ============================================================
# STEP 5: Kloning suara dengan Qwen3-TTS (script terpisah)
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Qwen3-TTS")
print("=" * 60)
print("Referensi sudah siap. Untuk mengkloning suara, jalankan:")
print("  python lab32_whisper.py         (membuat transkrip referensi)")
print("  python lab35_qwen_tts_full.py")

# ============================================================
# STEP 6: Audio Quality Analysis Visualization
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Reference Length Comparison Visualization")
print("="*60)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Energy distribution comparison
for ax_idx, (label, path) in enumerate([(f"{dur_3:.1f}s Reference", "references/reference_3s.wav"),
                                          (f"{dur_10:.1f}s Reference", "references/reference_10s.wav")]):
    clip, _ = load_audio(path)
    clip_np = clip.squeeze(0).numpy()

    # Frame energy
    frame_size = 512
    energies = [np.sqrt(np.mean(clip_np[i:i+frame_size]**2))
                for i in range(0, len(clip_np) - frame_size, frame_size)]
    t_frames = np.arange(len(energies)) * frame_size / sr

    color = "steelblue" if ax_idx == 0 else "coral"
    axes[0].plot(t_frames, energies, label=label, color=color, linewidth=1.5)

axes[0].set_title("Frame Energy: Short vs Long Reference")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("RMS Energy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Frequency content comparison
for ax_idx, (label, path) in enumerate([(f"{dur_3:.1f}s Reference", "references/reference_3s.wav"),
                                          (f"{dur_10:.1f}s Reference", "references/reference_10s.wav")]):
    clip, _ = load_audio(path)
    clip_np = clip.squeeze(0).numpy()
    fft = np.abs(np.fft.rfft(clip_np))
    freqs = np.fft.rfftfreq(len(clip_np), d=1/sr)
    color = "steelblue" if ax_idx == 0 else "coral"
    axes[1].semilogy(freqs, fft, label=label,
                     color=color, linewidth=0.8, alpha=0.7)

axes[1].set_title("Frequency Spectrum: Short vs Long Reference")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Magnitude (log scale)")
axes[1].set_xlim(0, 8000)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle("Lab 3.5 - Reference Audio Length Comparison", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("outputs/lab35_reference_comparison.png", dpi=150)
print("Saved: outputs/lab35_reference_comparison.png")
plt.close()

# ============================================================
# REFLECTION & ETHICAL NOTE
# ============================================================
print("\n" + "=" * 60)
print("REFLECTION & ETHICAL NOTE")
print("="*60)
print("""
Voice Cloning Quality (perkiraan umum, cocokkan dengan hasil kloningmu sendiri):
- 3s reference: Captures basic speaker tone but misses prosodic variety.
  Cloned voice may sound flat or lack natural rhythm.
- 10s reference: Better captures pitch range, speaking rate, accent.
  Cloned voice sounds more natural and speaker-consistent.

Expected artifacts in cloned voice:
- Robotic/flat intonation on long sentences
- Mispronounced rare words
- Slight background noise from reference bleeding into synthesis
- Unnatural pauses between words

Technical improvement idea:
- Use multiple reference clips (diverse prosody) + speaker embedding averaging
  to get a more representative voice profile.

Ethical Risks:
1. Identity fraud / impersonation: Voice can be used to deceive family, banks, 
   voice authentication systems. Mitigation: watermark all synthesized audio;
   require multi-factor verification beyond voice.
2. Disinformation / deepfakes: Fake statements attributed to real people.
   Mitigation: cryptographic signing of audio; public deepfake detectors
   integrated into social media platforms.

IMPORTANT: Only clone your own voice or classmates' voices with WRITTEN CONSENT.
Misuse violates laws in many jurisdictions (EU AI Act, Indonesia UU ITE, US state laws).
""")

print("\nLab 3.5 DONE. Outputs saved to outputs/ and references/")
print("To run full Qwen3-TTS cloning, see: lab35_qwen_tts_full.py")
