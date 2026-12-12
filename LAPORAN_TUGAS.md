# LAPORAN PROJECT BASED LEARNING
## Kecerdasan Buatan — Klasifikasi Emosi Ulasan Produk Berbahasa Indonesia (PRDECT-ID) Menggunakan Multinomial Naive Bayes (*From Scratch*)

> **Identitas Kelompok**
> - **Kelas**: `[ISI KELAS, misal: SE-48-01]`
> - **Kelompok**: `[ISI NOMOR KELOMPOK, misal: 03]`
> - **Anggota 1**: `[Nama Lengkap]` — `[NIM]`
> - **Anggota 2**: `[Nama Lengkap]` — `[NIM]`
> - **Program Studi**: S1 Rekayasa Perangkat Lunak — Telkom University

---

## 1. Deskripsi Kasus yang Dipilih

### 1.1 Latar Belakang Masalah
Pada platform *e-commerce* di Indonesia, ulasan pelanggan (*customer review*) berisi informasi penting mengenai kepuasan maupun keluhan terhadap produk. Analisis sentimen biasa umumnya hanya membagi ulasan menjadi dua polaritas (`Positive` dan `Negative`), sehingga belum mampu membedakan jenis emosi spesifik di balik ulasan tersebut (misalnya apakah pelanggan merasa sedih/kecewa, takut tertipu, atau marah).

Oleh karena itu, pada proyek ini dibangun sistem **Klasifikasi Emosi Teks Ulasan Produk Berbahasa Indonesia** secara otomatis ke dalam **5 kelas emosi** (`Anger`, `Fear`, `Happy`, `Love`, `Sadness`) menggunakan algoritma **Multinomial Naive Bayes** yang diimplementasikan secara manual (*from scratch*) tanpa library *machine learning* eksternal.

### 1.2 Deskripsi Dataset (`PRDECT-ID`)
Dataset yang digunakan adalah **Product Reviews Dataset for Emotions Classification Tasks - Indonesian (PRDECT-ID)** (`PRDECT-ID Dataset.csv`) yang diperoleh dari Mendeley Data (`https://data.mendeley.com/datasets/574v66hf2v/1`).

- **Jumlah total data**: 5.400 baris ulasan produk (0 data kosong pada kolom fitur & target; terdapat 95 teks ulasan duplikat).
- **Fitur yang digunakan**: `Customer Review` (teks ulasan pelanggan berbahasa Indonesia).
- **Target klasifikasi**: `Emotion` (5 kelas).

| Kelas Emosi (`Emotion`) | Sentimen Terkait | Jumlah Data | Persentase |
| :--- | :--- | :---: | :---: |
| `Happy` | Positive | 1.770 | 32,78% |
| `Sadness` | Negative | 1.202 | 22,26% |
| `Fear` | Negative | 920 | 17,04% |
| `Love` | Positive | 809 | 14,98% |
| `Anger` | Negative | 699 | 12,94% |
| **Total** | — | **5.400** | **100,00%** |

> **[KETERANGAN GAMBAR 1]**: *Masukkan screenshot grafik/tabel distribusi 5 kelas emosi dari dataset PRDECT-ID atau screenshot output Bagian `[2] Statistik Pemuatan Dataset` dari terminal.*

---

## 2. Analisa Proses Preprocessing

Proses *preprocessing* diimplementasikan pada fungsi `load_dataset()`, `clean_and_tokenize()`, `preprocess_corpus()`, dan `stratified_train_test_split()` di dalam file `klasifikasi_emosi_nb.py` menggunakan modul standar Python (`csv`, `re`, `random`, `collections`).

### 2.1 Tahapan Preprocessing Teks
Setiap teks pada kolom `Customer Review` diproses melalui tahapan berikut:

1. **Case Folding**: Mengubah seluruh huruf menjadi huruf kecil (`text.lower()`) agar kata seperti `"Bagus"` dan `"bagus"` dianggap sama.
2. **Pembersihan URL & Karakter Non-Alfabet**: Menghapus tautan (`http\S+|www\.\S+`), angka, tanda baca, serta emoji menggunakan pola regex `[^a-z\s]`.
3. **Tokenisasi**: Memecah kalimat bersih menjadi daftar kata (*tokens*) menggunakan `.split()`.
4. **Normalisasi Kata Tidak Baku (*Slang Normalization*)**: Memetakan singkatan dan kata tidak baku yang sering muncul di ulasan *e-commerce* Indonesia ke bentuk bakunya menggunakan kamus `SLANG_NORMALIZATION` (contoh: `yg` $\rightarrow$ `yang`, `gak`/`ga`/`tdk` $\rightarrow$ `tidak`, `bgt` $\rightarrow$ `banget`, `brg` $\rightarrow$ `barang`, `seller`/`seler` $\rightarrow$ `penjual`).
5. **Stopword Removal (Opsional via `--no-stopwords`)**: Menghapus kata umum yang tidak memiliki makna pembeda emosi menggunakan daftar `INDONESIAN_STOPWORDS`, serta menyaring kata dengan panjang $\le 1$ huruf.
   - **Catatan Penting**: Kata negasi seperti `"tidak"`, `"bukan"`, `"jangan"`, `"belum"`, dan `"kurang"` **sengaja dipertahankan** (tidak dimasukkan ke daftar stopword) karena sangat menentukan emosi negatif vs positif (misal `"tidak bagus"` vs `"bagus"`).

### 2.2 Contoh Hasil Preprocessing
Berikut contoh transformasi teks dari hasil eksekusi program (`[3] Contoh Hasil Preprocessing`):
- **Teks Asli** (`Happy`): *"Alhamdulillah berfungsi dengan baik. Packaging aman. Respon cepat dan ramah. Seller dan kurir amanah"*
- **Hasil Token** (dengan stopword removal): `['syukur', 'berfungsi', 'baik', 'packaging', 'aman', 'respons', 'cepat', 'ramah', 'penjual', 'kurir', 'amanah']`

### 2.3 Pembagian Data (*Stratified Train-Test Split*)
Dataset dibagi menjadi **80% Data Latih (4.320 data)** dan **20% Data Uji (1.080 data)** secara manual menggunakan `stratified_train_test_split(seed=42)`. Metode *stratified* dipilih agar proporsi kelima kelas emosi pada data latih dan data uji tetap seimbang:

| Kelas | Data Latih (80%) | Data Uji (20%) | Total |
| :--- | :---: | :---: | :---: |
| `Happy` | 1.416 | 354 | 1.770 |
| `Sadness` | 962 | 240 | 1.202 |
| `Fear` | 736 | 184 | 920 |
| `Love` | 647 | 162 | 809 |
| `Anger` | 559 | 140 | 699 |
| **Total** | **4.320** | **1.080** | **5.400** |

---

## 3. Desain Algoritma (Multinomial Naive Bayes *From Scratch*)

### 3.1 Kesesuaian Algoritma dengan Kasus
**Multinomial Naive Bayes** dipilih karena:
1. Dirancang khusus untuk data diskrit berupa frekuensi kemunculan kata (*Bag-of-Words*) pada klasifikasi teks multi-kelas.
2. Efisien secara komputasi pada ribuan data ulasan (waktu training dan inferensi < 1 detik tanpa library eksternal).
3. Memberikan interpretabilitas yang jelas melalui kata-kata dengan probabilitas tertinggi (*likelihood*) pada masing-masing kelas emosi.

### 3.2 Formulasi Matematis & Implementasi
Model diimplementasikan pada kelas `MultinomialNaiveBayes` di `klasifikasi_emosi_nb.py`:

1. **Pembentukan Vocabulary ($V$)**:
   Hanya kata pada data latih yang memiliki frekuensi kemunculan $\ge$ `min_word_freq` yang dimasukkan ke dalam `self.vocab`.
2. **Perhitungan Log-Prior**:
   $$P(c) = \frac{N_c}{N_{\text{total}}}, \quad \text{disimpan sebagai } \ln P(c)$$
   di mana $N_c$ adalah jumlah dokumen latih pada kelas $c$ dan $N_{\text{total}} = 4.320$.
3. **Perhitungan Log-Likelihood dengan Laplace Smoothing ($\alpha$)**:
   $$P(w \mid c) = \frac{\text{count}(w, c) + \alpha}{\text{total\_kata}(c) + \alpha \cdot |V|}$$
   Penggunaan *Laplace smoothing* ($\alpha > 0$) mencegah nilai probabilitas menjadi $0$ apabila terdapat kata di `vocab` yang tidak muncul di kelas $c$.
4. **Prediksi Kelas (`predict_one`)**:
   Untuk mencegah *numerical underflow* akibat perkalian banyak probabilitas kecil, seluruh perhitungan dilakukan dalam ruang logaritma:
   $$\hat{c} = \arg\max_{c \in C} \left[ \ln P(c) + \sum_{w \in d \cap V} \ln P(w \mid c) \right]$$

> **[KETERANGAN GAMBAR 2]**: *Opsional: Masukkan diagram alur program (flowchart) dari membaca CSV $\rightarrow$ Preprocessing $\rightarrow$ Training Multinomial Naive Bayes $\rightarrow$ Evaluasi.*

---

## 4. Pengujian Parameter & Model Evaluasi

Evaluasi dilakukan secara manual melalui fungsi `build_confusion_matrix()` dan `compute_metrics()` di `klasifikasi_emosi_nb.py` tanpa menggunakan `sklearn.metrics`.

### 4.1 Perbandingan Hasil Skenario Pengaturan Parameter

| Skenario | Perintah Eksekusi | Alpha ($\alpha$) | Min Freq | Stopword Removal | Ukuran Vocab | Accuracy | Macro F1 | Weighted F1 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (Default)** | `python klasifikasi_emosi_nb.py` | 1.0 | 2 | Aktif (`True`) | 3.329 | **59,44%** (642/1080) | 0,5436 | 0,5803 |
| **2** | `python klasifikasi_emosi_nb.py --alpha 0.5 --min-freq 1` | 0.5 | 1 | Aktif (`True`) | 7.281 | **60,09%** (649/1080) | 0,5482 | 0,5852 |
| **3 (Terbaik)** | `python klasifikasi_emosi_nb.py --alpha 1.0 --no-stopwords` | 1.0 | 2 | Nonaktif (`False`) | 3.454 | **61,11%** (660/1080) | 0,5679 | 0,6011 |

> **[KETERANGAN GAMBAR 3]**: *Masukkan screenshot terminal hasil running **Skenario 1 (Default)** yang menampilkan bagian `[1] Setting Parameter` sampai `[8] Uji Prediksi Kalimat Ulasan Baru`.*
>
> **[KETERANGAN GAMBAR 4]**: *Masukkan screenshot terminal hasil running **Skenario 3 (`--alpha 1.0 --no-stopwords`)** sebagai konfigurasi terbaik yang diuji.*

### 4.2 Detail Evaluasi Konfigurasi Terbaik (Skenario 3: Accuracy 61,11%)

#### A. Classification Report
| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Anger` | 0,5789 | 0,3929 | 0,4681 | 140 |
| `Fear` | 0,5427 | 0,4837 | 0,5115 | 184 |
| `Happy` | 0,6849 | 0,8475 | 0,7576 | 354 |
| `Love` | 0,6881 | 0,4630 | 0,5535 | 162 |
| `Sadness` | 0,5146 | 0,5875 | 0,5486 | 240 |
| **Macro Avg** | **0,6018** | **0,5549** | **0,5679** | **1.080** |
| **Weighted Avg** | **0,6096** | **0,6111** | **0,6011** | **1.080** |

#### B. Confusion Matrix (Baris = Aktual, Kolom = Prediksi)
| Aktual \ Prediksi | `Anger` | `Fear` | `Happy` | `Love` | `Sadness` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Anger`** | **55** | 26 | 4 | 0 | 55 |
| **`Fear`** | 22 | **89** | 11 | 0 | 62 |
| **`Happy`** | 1 | 7 | **300** | 32 | 14 |
| **`Love`** | 1 | 2 | 82 | **75** | 2 |
| **`Sadness`** | 16 | 40 | 41 | 2 | **141** |

### 4.3 Analisis Hasil Evaluasi
1. **Pengaruh Stopword Removal**: Menonaktifkan *stopword removal* justru meningkatkan akurasi dari **59,44%** menjadi **61,11%**. Hal ini terjadi karena kata-kata penguat seperti `"banget"` (kata dominan #2 pada kelas `Love` dengan probabilitas 0,0205) dan kata ganti orang membantu membedakan intensitas emosi (misal `Love` vs `Happy`).
2. **Performa Kelas `Happy`**: Memiliki F1-Score tertinggi (**0,7576**) karena jumlah data latih terbanyak (1.416) dan kata kunci yang sangat konsisten (`cepat`, `sesuai`, `bagus`).
3. **Kesalahan Prediksi Antar-Kelas Serupa**:
   - Sebagian besar kesalahan pada kelas `Love` (82 dari 162) diprediksi sebagai `Happy` karena keduanya sama-sama merupakan sentimen positif dengan kosakata yang mirip.
   - Kelas negatif (`Anger`, `Fear`, `Sadness`) sering saling tertukar (misal 55 data `Anger` dan 62 data `Fear` terprediksi sebagai `Sadness`) karena sama-sama didominasi kata `tidak`, `barang`, dan `penjual`, serta jumlah kelas `Sadness` lebih besar dibanding `Anger` dan `Fear`.
4. **Uji Kalimat Baru**: Pada skenario terbaik, 4 dari 5 kalimat uji berhasil diprediksi sesuai konteks emosinya (`Happy`, `Sadness`, `Fear`, `Love`), sementara kalimat bernada marah tanpa kata kunci eksplisit seperti `"marah"` terprediksi `Sadness` karena kemiripan kosakata keluhan.

---

## 5. Kesimpulan

1. Sistem klasifikasi 5 kelas emosi (`Anger`, `Fear`, `Happy`, `Love`, `Sadness`) pada dataset ulasan produk berbahasa Indonesia (`PRDECT-ID`) berhasil dibangun menggunakan **Multinomial Naive Bayes (*from scratch*)** dengan Python murni tanpa library ML eksternal.
2. Tahap *preprocessing* (khususnya menjaga kata negasi dan kata penguat emosi seperti `"banget"`) berpengaruh nyata terhadap performa model, menghasilkan akurasi tertinggi **61,11%** pada konfigurasi `--alpha 1.0 --min-freq 2 --no-stopwords`.
3. Tantangan utama pada dataset ini adalah tumpang-tindih kosakata antar emosi yang berada pada polaritas sentimen yang sama (`Happy` vs `Love`, serta `Anger`/`Fear` vs `Sadness`).

---

## 6. Pembagian Peran Anggota Kelompok

> *[SESUAIKAN DENGAN PEMBAGIAN TUGAS NYATA KELOMPOK ANDA]*

| Nama Anggota | NIM | Peran / Kontribusi |
| :--- | :--- | :--- |
| `[Nama Anggota 1]` | `[NIM 1]` | Eksplorasi dataset `PRDECT-ID`, perancangan fungsi *preprocessing* (`SLANG_NORMALIZATION`, `INDONESIAN_STOPWORDS`, `clean_and_tokenize`, *stratified split*), penyusunan bagian Preprocessing pada laporan & slide. |
| `[Nama Anggota 2]` | `[NIM 2]` | Implementasi algoritma `MultinomialNaiveBayes`, modul evaluasi (`build_confusion_matrix`, `compute_metrics`), pengujian variasi parameter, serta penyusunan bagian Desain Algoritma & Evaluasi pada laporan & slide. |
