# Evaluasi dan Mitigasi Visual Hallucination pada Gemma 3 dengan Prompt Bahasa Indonesia

Repositori eksperimen resmi untuk tugas praktikum mata kuliah **25TI3106 - Metodologi Penelitian (Praktek)**, Program Studi D4 Teknik Informatika, Politeknik Negeri Bandung (POLBAN).

## Anggota Kelompok (Kelas 3A-TI4)
- **Faris Ichsan Alyawa** (241524010)
- **Rizki Nurmahmudi** (241524027)

## Ringkasan Penelitian
Penelitian ini mengevaluasi tingkat *visual object hallucination* pada Vision-Language Model multimodal tunggal (**Google Gemma 3**, `google/gemma-3-4b-it`) ketika diberikan instruksi dalam Bahasa Indonesia dibandingkan Bahasa Inggris, menganalisis pengaruh variasi karakteristik linguistik *prompt* (kompleksitas rendah–sedang–tinggi, ambiguitas, dan pertanyaan *leading*), serta menguji efektivitas teknik mitigasi *training-free* berbasis *in-context prompt engineering* (*few-shot prompting*, instruksi *abstention* `"tidak tahu"`, dan kombinasi keduanya).

## Struktur Direktori
```text
vlm-id-hallucination-eval/
├── configs/
│   └── config.json              # Parameter kontrol statis & hyperparameter inferensi
├── data/
│   └── .gitkeep                 # Tempat dataset_manifest.json (500 sampel MSCOCO val2014)
├── prompts/
│   └── prompt_templates.json    # Templat prompt paralel EN-ID, variasi linguistik, & mitigasi
├── results/
│   └── .gitkeep                 # Log inferensi mentah & hasil uji statistik (diabaikan git jika besar)
├── src/
│   ├── prepare_dataset.py       # Sampling deterministik & group splitting (10% Val : 90% Test)
│   ├── run_inference.py         # Skrip inferensi stateless Gemma 3 (seed=42, temperature=0.0)
│   └── evaluate.py              # Rule-based answer parser, metrik POPE, & uji hipotesis statistik
├── .gitignore
├── requirements.txt
└── README.md
```

## Panduan Reproducibility

### 1. Instalasi Lingkungan Eksekusi
Gunakan Python 3.10 atau 3.11 dengan akselerasi GPU CUDA:
```bash
python -m venv venv
source venv/bin/activate  # Pada Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Autentikasi Model Gemma 3
Model `google/gemma-3-4b-it` memerlukan persetujuan lisensi Gemma Terms of Use di Hugging Face Hub:
```bash
huggingface-cli login
```

### 3. Persiapan Dataset & Partisi Bebas Data Leakage
Unduh anotasi `instances_val2014.json` dan citra `val2014` dari situs resmi MSCOCO (`cocodataset.org`), lalu jalankan:
```bash
python src/prepare_dataset.py \
  --annotations_file /path/to/instances_val2014.json \
  --images_dir /path/to/val2014 \
  --config configs/config.json \
  --output_manifest data/dataset_manifest.json
```
Skrip ini memilih **500 gambar** secara deterministik (`random_seed = 42`), menyusun **3.000 pertanyaan POPE** (3 positif + 3 negatif per gambar), dan memisahkan partisi berdasarkan `image_id` (*group splitting*):
- **Validation / Few-Shot Calibration Pool (10%):** 50 gambar (300 pertanyaan)
- **Testing Set (90%):** 450 gambar (2.700 pertanyaan)

### 4. Eksekusi Inferensi Stateless
Jalankan inferensi untuk setiap skenario eksperimen pada *Testing Set*:
```bash
python src/run_inference.py \
  --manifest data/dataset_manifest.json \
  --images_dir /path/to/val2014 \
  --prompts prompts/prompt_templates.json \
  --config configs/config.json \
  --split test \
  --scenario baseline_id \
  --output results/baseline_id_outputs.jsonl
```

### 5. Evaluasi Metrik & Uji Statistik
```bash
python src/evaluate.py \
  --baseline results/baseline_en_outputs.jsonl \
  --target results/baseline_id_outputs.jsonl
```

## Etika & Lisensi
- **Dataset:** MSCOCO 2014 digunakan sesuai lisensi *Creative Commons Attribution 4.0 (CC BY 4.0)*.
- **Model:** Google Gemma 3 digunakan untuk riset akademik non-komersial sesuai *Gemma Terms of Use*.
- **Privasi:** Seluruh pemrosesan citra dilakukan secara otomatis menggunakan pengenal numerik `image_id` tanpa ekstraksi informasi identitas personal (PII).
