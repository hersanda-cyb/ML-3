import os
import subprocess
import whisper

# Cek ffmpeg tersedia (di Mac biasanya install lewat: brew install ffmpeg)
try:
    subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
except FileNotFoundError:
    raise RuntimeError(
        "ffmpeg tidak ditemukan. Install dulu dengan: brew install ffmpeg"
    )

model = whisper.load_model("base")

# Bahasa dikunci ke Inggris karena rekamannya berbahasa Inggris.
# Hapus argumen language kalau mau Whisper mendeteksi bahasanya sendiri.
result = model.transcribe(
    "my_speech.wav",
    language="en"
)

print(result["text"].strip())

os.makedirs("outputs", exist_ok=True)  # pastikan folder outputs ada
with open("outputs/transcription.txt", "w", encoding="utf-8") as f:
    f.write(result["text"].strip())

# awal nya saya menggunakan tiny dan hasil dari audionya tidak seberapa akurat
# pada akhirnya saya menggantinya menggunakan base dan terbukti hasilnya lebih akurat
