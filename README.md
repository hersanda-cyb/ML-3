<div align="center">

# 🎙️ ML-3: Audio, Deret Waktu, dan Multimodal

**Mengenali kata dari suara, mengubah ucapan jadi teks, meramal deret waktu, sampai mengkloning suara sendiri.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Whisper](https://img.shields.io/badge/Whisper-412991?style=for-the-badge&logo=openai&logoColor=white)
![Akurasi](https://img.shields.io/badge/Pengenalan_kata-89,2%25-2E7D32?style=for-the-badge)

<img src="assets/lab31_confusion_matrix.png" alt="Confusion matrix pengenalan 10 kata dengan Transformer" width="560">

<sub>Transformer mengenali 10 kata perintah dari suara (Lab 3.1)</sub>

</div>

## ✨ Isi proyek

| Lab | Yang dikerjakan | Data |
|---|---|---|
| 🔊 **3.1** | Klasifikasi kata dari suara: CNN vs Transformer | SpeechCommands |
| 📝 **3.2** | Ucapan menjadi teks dengan Whisper | Rekaman sendiri |
| 📈 **3.3** | Peramalan deret waktu: baseline vs model neural | Data sintetis |
| 🧩 **3.4** | Menggabungkan gambar dan metadata | CIFAR-10 |
| 🗣️ **3.5** | Kloning suara dengan Qwen3-TTS | Rekaman sendiri |

## 📊 Hasil

### Lab 3.1: pengenalan kata

| Model | Parameter | Akurasi validasi |
|---|---:|---:|
| CNN 2D kecil | 94.410 | 74,9% |
| 🏆 **Transformer kecil** | **289.546** | **89,2%** |

Dilatih 20 epoch dengan 5.000 rekaman (500 per kata) dan divalidasi dengan 1.000 rekaman. CNN ini merata-ratakan seluruh sumbu waktu, jadi urutan bunyinya sebagian besar hilang, sedangkan Transformer tetap menyimpannya.

![Kurva training CNN dan Transformer](assets/lab31_kurva_training.png)

### Lab 3.3: peramalan deret waktu

| Model | MSE validasi (makin kecil makin baik) |
|---|---:|
| 🏆 **Transformer** | **0,211** |
| Naive (ulang nilai terakhir) | 0,270 |
| Moving average | 0,322 |
| CNN 1D | 0,386 |

Hanya Transformer yang mengalahkan baseline naive. Ini pengingat bahwa model neural tidak otomatis lebih baik daripada cara sederhana.

![Perbandingan MSE](assets/lab33_perbandingan_mse.png)

### Lab 3.4: gambar + metadata

| Model | Akurasi validasi |
|---|---:|
| Gambar saja | 35,7% |
| Gambar + kecerahan | 35,4% |
| Gambar + metadata sintetis | 65,6% |

> [!NOTE]
> Metadata sintetis dibuat dari label, jadi 65,6% hanyalah batas atas, bukan kemampuan yang sebenarnya. Metadata asli (kecerahan gambar) tidak memberi peningkatan yang berarti.

![Perbandingan akurasi fusion](assets/lab34_akurasi.png)

## 🚀 Coba sendiri

```bash
git clone https://github.com/hersanda-cyb/ML-3.git
cd ML-3
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Tanpa rekaman suara** (dataset diunduh otomatis):

```bash
python lab31_audio_classification.py    # mengunduh sekitar 2,4 GB
python lab33_forecasting.py
python lab34_multimodal_fusion.py
```

**Dengan rekaman suara.** Simpan rekaman berbahasa Inggris, idealnya 10 detik atau lebih, sebagai `my_speech.wav`. Whisper juga butuh `ffmpeg` (Mac: `brew install ffmpeg`).

```bash
python prepare_audio.py             # ubah ke 16 kHz mono
python lab32_whisper.py             # ucapan jadi teks
python lab35_voice_cloning.py       # siapkan dan analisis referensi
python lab35_qwen_tts_full.py       # kloning suara
```

Hasil disimpan di folder `outputs/`. GPU dipakai otomatis kalau ada, baik CUDA maupun MPS (Mac Apple Silicon).

<details>
<summary><b>Isi tiap file</b></summary>

<br>

| File | Fungsi |
|---|---|
| `utils.py` | Pemilihan device, seed, dan pembaca audio |
| `prepare_audio.py` | Mengubah rekaman ke 16 kHz mono |
| `lab31_audio_classification.py` | Lab 3.1 |
| `lab32_whisper.py` | Lab 3.2 dengan paket `openai-whisper` |
| `lab32_whisper_asr.py` | Lab 3.2 dengan Hugging Face Transformers |
| `lab33_forecasting.py` | Lab 3.3 |
| `lab34_multimodal_fusion.py` | Lab 3.4 |
| `lab35_voice_cloning.py` | Lab 3.5: analisis audio referensi dan demo TTS |
| `lab35_qwen_tts_full.py` | Lab 3.5: kloning suara |

</details>

## 🔒 Etika dan privasi

Kloning suara bisa disalahgunakan untuk penipuan. Gunakan hanya suara sendiri atau suara orang yang sudah memberi izin tertulis. Rekaman dan hasil kloning sengaja tidak disertakan di repo ini.

---

<div align="center">

Proyek praktikum Machine Learning oleh [**@hersanda-cyb**](https://github.com/hersanda-cyb)

</div>
