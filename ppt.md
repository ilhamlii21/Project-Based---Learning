# Struktur & Materi Slide Presentasi (PPT)
**Durasi Presentasi:** Maksimal 5 menit (+ tanya jawab maks 15 menit)  
**Target Jumlah Slide:** 8 Slide (~35–40 detik per slide)  
**Catatan:** Pastikan isi slide tetap ringkas (poin-poin utama), jangan penuh paragraf.

---

## Slide 1: Judul & Identitas Kelompok
**Judul:** Klasifikasi Emosi Ulasan Produk Berbahasa Indonesia (`PRDECT-ID`) Menggunakan Multinomial Naive Bayes (*From Scratch*)  
**Subjudul:** Project Based Learning — Kecerdasan Buatan (S1 Rekayasa Perangkat Lunak)  
**Isi:**
- Kelas: `[ISI KELAS]` | Kelompok: `[ISI KELOMPOK]`
- Anggota 1: `[Nama Lengkap]` (`[NIM]`)
- Anggota 2: `[Nama Lengkap]` (`[NIM]`)

> **Visual:** Logo Telkom University / ikon NLP & E-Commerce sederhana.

---

## Slide 2: Pemahaman Masalah & Dataset
**Judul:** Latar Belakang & Dataset `PRDECT-ID`  
**Isi (Poin Singkat):**
- **Masalah:** Analisis sentimen biasa hanya membedakan `Positive` vs `Negative`, belum menangkap emosi spesifik pembeli (marah, takut, kecewa/sedih, senang, suka).
- **Solusi:** Klasifikasi **5 kelas emosi** (`Emotion`) dari teks ulasan (`Customer Review`).
- **Dataset:** `PRDECT-ID Dataset.csv` — **5.400 ulasan** produk e-commerce Indonesia (0 data kosong):
  - `Happy`: 1.770 (32,8%) | `Love`: 809 (15,0%) *(Sentimen Positive)*
  - `Sadness`: 1.202 (22,3%) | `Fear`: 920 (17,0%) | `Anger`: 699 (12,9%) *(Sentimen Negative)*

> **Visual:** Diagram batang / pie chart distribusi 5 kelas emosi.

---

## Slide 3: Preprocessing Data (*From Scratch*)
**Judul:** Tahapan Preprocessing Teks  
**Isi:**
1. **Case Folding & Cleaning:** Huruf kecil, hapus URL, angka, tanda baca, dan emoji.
2. **Tokenisasi:** Pemecahan kalimat menjadi token kata.
3. **Slang Normalization:** Mengubah singkatan ke kata baku (`yg` $\rightarrow$ `yang`, `gak`/`tdk` $\rightarrow$ `tidak`, `bgt` $\rightarrow$ `banget`, `brg` $\rightarrow$ `barang`).
4. **Stopword Removal (Opsional):** Kata negasi (`tidak`, `bukan`, `kurang`) **tetap dipertahankan** agar makna negatif tidak hilang.
5. **Stratified Split (80:20):** **4.320 Data Latih** & **1.080 Data Uji** (proporsi kelas tetap seimbang).

> **Visual:** Contoh transformasi 1 kalimat ulasan (Asli $\rightarrow$ Tokens bersih).

---

## Slide 4: Desain Algoritma (Multinomial Naive Bayes)
**Judul:** Implementasi Multinomial Naive Bayes (*From Scratch*)  
**Isi:**
- Dibangun **100% tanpa library ML eksternal** (hanya Python Standard Library: `csv`, `re`, `math`, `random`, `collections`).
- **Tahap Training (`fit`):**
  - Menghitung Log-Prior: $\ln P(c) = \ln(N_c / N_{\text{total}})$
  - Menghitung Log-Likelihood dengan **Laplace Smoothing ($\alpha$)**:
    $$P(w \mid c) = \frac{\text{count}(w, c) + \alpha}{\text{total\_kata}(c) + \alpha \cdot |V|}$$
- **Tahap Prediksi (`predict_one`):**
  - Menjumlahkan $\ln P(c) + \sum \ln P(w \mid c)$ untuk mencegah *underflow*, lalu memilih kelas dengan skor tertinggi.

> **Visual:** Flowchart singkat alur program (`CSV` $\rightarrow$ `Preprocessing` $\rightarrow$ `Naive Bayes` $\rightarrow$ `Evaluasi`).

---

## Slide 5: Hasil Pengujian Parameter
**Judul:** Perbandingan Skenario Eksperimen  
**Isi (Tabel Ringkas):**

| Skenario | Alpha ($\alpha$) | Min Freq | Stopword Removal | Vocab | Accuracy | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 (Default) | 1.0 | 2 | Aktif | 3.329 | 59,44% | 0,5436 |
| 2 | 0.5 | 1 | Aktif | 7.281 | 60,09% | 0,5482 |
| **3 (Terbaik)** | **1.0** | **2** | **Nonaktif** | **3.454** | **61,11%** | **0,5679** |

**Highlight:** Menonaktifkan *stopword removal* menaikkan akurasi menjadi **61,11% (660/1080 benar)**.

> **Visual:** Screenshot terminal output Skenario 3 (`python klasifikasi_emosi_nb.py --alpha 1.0 --no-stopwords`).

---

## Slide 6: Evaluasi Detail (Skenario Terbaik: 61,11%)
**Judul:** Classification Report & Confusion Matrix  
**Isi:**
- **Kelas Terbaik:** `Happy` (F1-Score **0,7576**; Recall **84,75%**) karena data paling banyak dan kata kunci khas (`cepat`, `sesuai`, `bagus`).
- **Kelas Lainnya:** `Love` (F1: 0,5535), `Sadness` (F1: 0,5486), `Fear` (F1: 0,5115), `Anger` (F1: 0,4681).
- **Uji Kalimat Baru:** Berhasil memprediksi `Happy`, `Sadness`, `Fear`, dan `Love` secara tepat dari teks ulasan baru.

> **Visual:** Tabel/heatmap **Confusion Matrix 5×5** dari hasil program + screenshot `[8] Uji Prediksi Kalimat Ulasan Baru`.

---

## Slide 7: Analisis & Pendapat Kelompok
**Judul:** Analisis Hasil & Kendala Model  
**Isi (Pendapat Terhadap Output):**
1. **Mengapa akurasi naik saat stopword tidak dihapus?**  
   Kata seperti `"banget"`, `"sangat"`, dan `"sekali"` ternyata membawa bobot intensitas emosi (contoh: `"banget"` menjadi kata dominan #2 pada kelas `Love`).
2. **Mengapa kelas negatif sering tertukar (`Anger` / `Fear` $\rightarrow$ `Sadness`)?**  
   Ketiganya memakai kosakata keluhan yang mirip (`tidak`, `barang`, `penjual`, `rusak`) dan data `Sadness` lebih dominan.
3. **Saran Pengembangan:** Penambahan fitur *n-gram* (bigram/frasa seperti `"tidak sesuai"`) atau TF-IDF manual untuk membedakan konteks lebih tajam.

---

## Slide 8: Pembagian Peran & Penutup
**Judul:** Kontribusi Anggota & Terima Kasih  
**Isi:**
- **Anggota 1 (`[Nama 1]`):** Eksplorasi dataset, modul *preprocessing* (normalisasi slang, stopword, *stratified split*), dokumentasi preprocessing.
- **Anggota 2 (`[Nama 2]`):** Implementasi `MultinomialNaiveBayes` (*from scratch*), modul evaluasi, eksperimen parameter, analisis hasil.
- **Penutup:** Terima kasih — Siap untuk sesi tanya jawab.

---

## Tips Pembagian Bicara (Total ~4,5 Menit)
- **Anggota 1 (~2 menit):** Slide 1, 2, dan 3 (Masalah, Dataset, Preprocessing).
- **Anggota 2 (~2,5 menit):** Slide 4, 5, 6, 7, dan 8 (Algoritma, Hasil Eksperimen, Evaluasi, Analisis & Penutup).
