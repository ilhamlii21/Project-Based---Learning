# Klasifikasi Emosi Ulasan Produk Berbahasa Indonesia (PRDECT-ID) Menggunakan Multinomial Naive Bayes (*From Scratch*)

Proyek ini dibuat untuk memenuhi tugas **Project Based Learning (PBL)** mata kuliah **Kecerdasan Buatan** — Program Studi S1 Rekayasa Perangkat Lunak, Universitas Telkom Purwokerto (Semester Ganjil 2026/2027).

Sistem ini mengklasifikasikan teks ulasan pelanggan berbahasa Indonesia (`Customer Review`) ke dalam **5 kelas emosi** (`Anger`, `Fear`, `Happy`, `Love`, `Sadness`) menggunakan algoritma **Multinomial Naive Bayes** yang diimplementasikan **100% dari nol (*from scratch*)** hanya dengan **Python Standard Library** (tanpa library *machine learning* atau NLP eksternal seperti `scikit-learn`, `nltk`, `sastrawi`, atau `pandas`).

---

## Anggota Kelompok

| Nama Lengkap | NIM | Peran Utama |
| :--- | :---: | :--- |
| **Berlian Seva Astryana** | `2311104067` | Eksplorasi dataset, perancangan *preprocessing* (*slang normalization*, *stopword*, *stratified split*), penyusunan slide presentasi |
| **Ilham Lii Assidaq** | `2311104068` | Implementasi `MultinomialNaiveBayes` & evaluasi (*from scratch*), pengujian variasi parameter, penyusunan laporan tugas |

---

## Fitur & Kepatuhan Aturan Tugas

- **Bahasa Pemrograman**: Python 3 (tanpa dependensi eksternal / `pip install`).
- **Hanya Python Standard Library**: Menggunakan `argparse`, `csv`, `math`, `os`, `random`, `re`, dan `collections` (`Counter`, `defaultdict`).
- **Bebas Library Algoritma**: Seluruh proses *preprocessing*, pembagian data, pelatihan (*training*), prediksi, dan perhitungan metrik evaluasi ditulis secara manual agar sesuai 100% dengan ketentuan PBL.
- **Terdokumentasi Rapi**: Setiap fungsi, class, dan tahapan logika dilengkapi komentar dan *docstring* penjelas.

---

## Struktur Direktori

```text
tugasuas/
├── Product Reviews Dataset for Emotions Classification Tasks - Indonesian (PRDECT-ID) Dataset/
│   └── PRDECT-ID Dataset.csv                               # Dataset utama (5.400 ulasan)
├── Aturan Project Based Learning- 2627 Ganjil (1).pdf      # Dokumen aturan & rubrik penilaian PBL
├── link dataset.txt                                        # Sumber asli dataset (Mendeley Data)
├── klasifikasi_emosi_nb.py                                 # Program utama Python (1 file, from scratch)
├── STRUKTUR_CODE.md                                        # Dokumentasi detail struktur fungsi & baris kode
├── LAPORAN_TUGAS.md                                        # Draft laporan lengkap format Markdown
├── ppt.md                                                  # Materi & struktur slide presentasi (8 slide)
└── README.md                                               # Panduan proyek ini
```

---

## Deskripsi Dataset (`PRDECT-ID`)

Dataset bersumber dari Mendeley Data (`https://data.mendeley.com/datasets/574v66hf2v/1`) dengan total **5.400 baris data** (0 nilai kosong pada `Customer Review` dan `Emotion`, serta 95 teks ulasan duplikat).

- **Fitur Input**: `Customer Review` (teks ulasan produk berbahasa Indonesia)
- **Target Klasifikasi**: `Emotion` (5 kelas)

| Kelas Emosi (`Emotion`) | Sentimen Terkait | Jumlah Data | Persentase |
| :--- | :--- | :---: | :---: |
| `Happy` | Positive | 1.770 | 32,78% |
| `Sadness` | Negative | 1.202 | 22,26% |
| `Fear` | Negative | 920 | 17,04% |
| `Love` | Positive | 809 | 14,98% |
| `Anger` | Negative | 699 | 12,94% |
| **Total** | — | **5.400** | **100,00%** |

---

## Arsitektur & Alur Program (`klasifikasi_emosi_nb.py`)

Program berjalan secara berurutan melalui 4 bagian utama:

1. **Preprocessing Data (`load_dataset`, `clean_and_tokenize`, `preprocess_corpus`, `stratified_train_test_split`)**
   - **Case Folding**: Mengubah seluruh huruf menjadi huruf kecil.
   - **Pembersihan Teks**: Menghapus URL, angka, tanda baca, dan emoji (`[^a-z\s]`).
   - **Tokenisasi**: Memecah kalimat menjadi daftar token kata.
   - **Normalisasi Slang (`SLANG_NORMALIZATION`)**: Mengubah kata tidak baku/singkatan ke bentuk baku (misal `yg` $\rightarrow$ `yang`, `gak`/`ga`/`tdk` $\rightarrow$ `tidak`, `bgt` $\rightarrow$ `banget`, `brg` $\rightarrow$ `barang`, `seller` $\rightarrow$ `penjual`).
   - **Stopword Removal (`INDONESIAN_STOPWORDS`, opsional)**: Menghapus kata umum/penghubung. Kata negasi (`tidak`, `bukan`, `jangan`, `belum`, `kurang`) **sengaja dipertahankan** agar polaritas negatif tidak hilang.
   - **Stratified Train-Test Split (80:20)**: Membagi data menjadi **4.320 Data Latih** dan **1.080 Data Uji** dengan menjaga proporsi setiap kelas tetap seimbang.

2. **Algoritma Multinomial Naive Bayes (`MultinomialNaiveBayes`)**
   - Membangun *vocabulary* ($V$) dari kata yang muncul minimal `min_word_freq` kali pada data latih.
   - Menghitung **Log-Prior**: $\ln P(c) = \ln\left(\frac{N_c}{N_{\text{total}}}\right)$.
   - Menghitung **Log-Likelihood** dengan **Laplace Smoothing ($\alpha$)**:
     $$P(w \mid c) = \frac{\text{count}(w, c) + \alpha}{\text{total\_kata}(c) + \alpha \cdot |V|}$$
   - Melakukan prediksi (`predict_one`) dalam ruang logaritma untuk mencegah *numerical underflow*:
     $$\hat{c} = \arg\max_{c \in C} \left[ \ln P(c) + \sum_{w \in d \cap V} \ln P(w \mid c) \right]$$

3. **Evaluasi Model (`build_confusion_matrix`, `compute_metrics`, `format_evaluation_report`)**
   - Menghitung **Confusion Matrix ($5 \times 5$)**, **Accuracy**, **Precision**, **Recall**, **F1-Score** (per kelas, *Macro Avg*, dan *Weighted Avg*) secara manual.

4. **Program Utama (`parse_args`, `main`)**
   - Menampilkan ringkasan parameter, statistik dataset, contoh tokenisasi, hasil evaluasi, 8 kata paling dominan per kelas emosi, serta uji prediksi pada 5 contoh kalimat ulasan baru.

---

## Cara Menjalankan Program

Pastikan Anda sudah berada di direktori root proyek (`d:\TEL-U-SM-7-MATKUL\ai\tugasuas`), lalu jalankan perintah menggunakan Python 3:

### 1. Menjalankan dengan Pengaturan Default
```bash
python klasifikasi_emosi_nb.py
```

### 2. Menjalankan Variasi Parameter Eksperimen
```bash
# Skenario 2: Laplace alpha = 0.5 dan min_freq = 1
python klasifikasi_emosi_nb.py --alpha 0.5 --min-freq 1

# Skenario 3 (Terbaik): Laplace alpha = 1.0 tanpa stopword removal
python klasifikasi_emosi_nb.py --alpha 1.0 --no-stopwords
```

### 3. Daftar Lengkap Parameter CLI

| Parameter | Default | Keterangan |
| :--- | :--- | :--- |
| `--dataset` | `Product Reviews Dataset...\PRDECT-ID Dataset.csv` | Path menuju file CSV dataset |
| `--alpha` | `1.0` | Nilai *Laplace smoothing* ($\alpha$) |
| `--test-size` | `0.2` | Proporsi data uji (default 20% = 1.080 data) |
| `--min-freq` | `2` | Frekuensi minimum kata untuk masuk vocabulary |
| `--seed` | `42` | *Random seed* untuk pengacakan split data |
| `--no-stopwords` | `False` | Nonaktifkan penghapusan stopword |
| `--no-normalization` | `False` | Nonaktifkan normalisasi kata slang |
| `--deduplicate` | `False` | Hapus teks ulasan yang duplikat |

---

## Ringkasan Hasil Eksperimen

| Skenario | Alpha ($\alpha$) | Min Freq | Stopword Removal | Ukuran Vocab | Accuracy | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (Default)** | `1.0` | `2` | Aktif (`True`) | 3.329 | 59,44% (642/1080) | 0,5436 | 0,5803 |
| **2** | `0.5` | `1` | Aktif (`True`) | 7.281 | 60,09% (649/1080) | 0,5482 | 0,5852 |
| **3 (Terbaik)** | `1.0` | `2` | Nonaktif (`False`) | 3.454 | **61,11% (660/1080)** | **0,5679** | **0,6011** |

### Temuan Utama
- **Pengaruh Stopword Removal**: Menonaktifkan penghapusan stopword meningkatkan akurasi dari **59,44%** menjadi **61,11%**, karena kata penguat seperti `"banget"` (kata dominan #2 pada kelas `Love`) membantu membedakan intensitas emosi antar kelas positif (`Love` vs `Happy`).
- **Kelas `Happy`** memperoleh performa terbaik (F1-Score **0,7576**, Recall **84,75%**) karena proporsi data paling besar (1.770) dan kata kunci yang sangat konsisten (`cepat`, `sesuai`, `bagus`).
- **Tumpang-tindih Kelas**: Kelas negatif (`Anger`, `Fear`, `Sadness`) sering saling tertukar karena menggunakan kosakata keluhan yang mirip (`tidak`, `barang`, `penjual`).

---

## Checklist Pengumpulan Tugas (LMS CeLOE — Minggu 16)

- [ ] **Source Code Program**: `klasifikasi_emosi_nb.py` (disertai folder dataset jika diperlukan untuk *re-run*).
- [ ] **Laporan Tugas (`.PDF`)**: Di-export dari Google Docs tab `PBL` setelah semua screenshot dan pembagian peran dipastikan lengkap.
- [ ] **Slide Presentasi**: Dibuat berdasarkan materi di `ppt.md` (durasi presentasi maks 5 menit).
- [ ] **Packing `.ZIP`**: Setiap anggota mengumpulkan file `.ZIP` masing-masing dengan isi yang sama dan format nama:
  ```text
  KELAS_KELOMPOK_NIM.zip
  Contoh: SE4801_03_2311104068.zip
  ```
