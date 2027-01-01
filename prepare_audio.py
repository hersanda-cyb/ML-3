"""
prepare_audio.py - Convert my_speech.wav to 16kHz mono for all labs
Run this first before any other lab script.
"""

import os
import torchaudio
import soundfile as sf

from utils import load_audio

INPUT = "my_speech.wav"
OUTPUT = "my_speech_16k.wav"
TARGET_SR = 16000

if not os.path.exists(INPUT):
    print(f"ERROR: {INPUT} not found. Place your speech file in this folder.")
    raise SystemExit(1)

waveform, sr = load_audio(INPUT)
print(f"Loaded: {INPUT} | SR={sr} | Shape={waveform.shape} | Duration={waveform.shape[1]/sr:.2f}s")

# Stereo → mono
if waveform.shape[0] > 1:
    waveform = waveform.mean(dim=0, keepdim=True)
    print("Converted: stereo → mono")

# Resample to 16kHz
if sr != TARGET_SR:
    resampler = torchaudio.transforms.Resample(sr, TARGET_SR)
    waveform = resampler(waveform)
    print(f"Resampled: {sr}Hz → {TARGET_SR}Hz")

sf.write(OUTPUT, waveform.squeeze(0).numpy(), TARGET_SR)
print(f"Saved:  {OUTPUT} | Duration={waveform.shape[1]/TARGET_SR:.2f}s")
print("Audio preparation complete. Ready for all labs.")
