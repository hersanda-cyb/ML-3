"""
Lab 3.2 (alternatif) - ASR dengan Whisper lewat Hugging Face Transformers
lab32_whisper.py memakai paket openai-whisper, script ini memakai transformers.

Run: python lab32_whisper_asr.py
"""

import os
from pathlib import Path

import torch
import torchaudio
import soundfile as sf
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

from utils import get_device, load_audio

# 1. Penentuan Path Kerja Otomatis
FOLDER_KERJA = Path(__file__).resolve().parent
os.chdir(FOLDER_KERJA)

AUDIO_FILE = "my_speech_16k.wav"

print("============================================================")
print("STEP 1: Loading & Verifying Your Speech File")
print("============================================================")

# Jika file 'my_speech_16k.wav' belum ada, cari file .wav lain di folder tersebut untuk dikoversi otomatis
if not os.path.exists(AUDIO_FILE):
    print(f"⚠️  File '{AUDIO_FILE}' tidak ditemukan di {FOLDER_KERJA}")
    
    # Mencari alternatif file .wav di dalam folder
    files_di_folder = [f for f in os.listdir(".") if f.endswith(".wav")]
    
    if files_di_folder:
        file_alternatif = files_di_folder[0]
        print(f"🔄 Menemukan file alternatif: '{file_alternatif}'. Memulai konversi otomatis ke 16kHz...")
        
        # Load file alternatif dan resample ke 16000Hz agar sesuai standar Whisper
        waveform, sr = load_audio(file_alternatif)
        if sr != 16000:
            waveform = torchaudio.functional.resample(waveform, sr, 16000)
        
        # Simpan menjadi my_speech_16k.wav
        audio_mono = waveform.mean(dim=0).numpy()
        sf.write(AUDIO_FILE, audio_mono, 16000)
        print(f"✅ Berhasil membuat file: '{AUDIO_FILE}'")
    else:
        raise FileNotFoundError(f"❌ Tidak ada file .wav sama sekali di folder '{FOLDER_KERJA}'. Pastikan kamu sudah memindahkan file audio hasil unduhanmu ke folder ini terlebih dahulu!")

# Memuat file audio yang sudah dipastikan ada
waveform, sr = load_audio(AUDIO_FILE)
print(f"✅ Audio sukses dimuat! Durasi: {waveform.shape[1]/sr:.2f} detik | Sample Rate: {sr}Hz")

# 2. Pilih perangkat (CUDA / MPS / CPU)
DEVICE = get_device()
print(f"🚀 Perangkat keras yang digunakan: {DEVICE.upper()}")

# 3. Proses Transkripsi Menggunakan Whisper ASR
print("\n============================================================")
print("STEP 2: Initializing OpenAI Whisper Model")
print("============================================================")
MODEL_NAME = "openai/whisper-base"  # base lebih akurat daripada tiny untuk rekaman ini

try:
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL_NAME, 
        torch_dtype=torch.float32
    ).to(DEVICE)
    print("✅ Model Whisper sukses dimuat!")
except Exception as e:
    print(f"❌ Gagal memuat model Whisper: {e}")
    raise e

print("\n============================================================")
print("STEP 3: Running Automated Speech Recognition (ASR)")
print("============================================================")

# Mengubah audio numpy menjadi bentuk input yang dipahami Whisper
inputs = processor(waveform.squeeze().numpy(), sampling_rate=16000, return_tensors="pt").to(DEVICE)

with torch.no_grad():
    generated_ids = model.generate(inputs.input_features, language="en", task="transcribe")

transkripsi = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

print("\n🎯 Hasil Transkripsi Suara Anda:")
print(f"👉 \"{transkripsi}\"")
print("\n============================================================")
