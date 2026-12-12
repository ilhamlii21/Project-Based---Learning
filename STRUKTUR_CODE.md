# Struktur Kode Program: `klasifikasi_emosi_nb.py`

Dokumen ini menjelaskan struktur lengkap program **`klasifikasi_emosi_nb.py`** untuk klasifikasi emosi ulasan produk (**PRDECT-ID**) menggunakan algoritma **Multinomial Naive Bayes (*From Scratch*)**.

---

## 1. Informasi Umum
- **File Program**: `klasifikasi_emosi_nb.py`
- **Dataset**: `PRDECT-ID Dataset.csv` (5.400 data ulasan produk berbahasa Indonesia)
- **Target Klasifikasi**: Kolom `Emotion` (5 kelas: `Anger`, `Fear`, `Happy`, `Love`, `Sadness`)
- **Fitur Input**: Kolom `Customer Review`
- **Library yang Digunakan** (*hanya Python Standard Library, tanpa library ML/NLP eksternal*):
  - `argparse` (pengaturan parameter CLI)
  - `csv` (pembacaan file dataset CSV)
  - `math` (perhitungan logaritma & eksponensial)
  - `os` (pengaturan path file dataset)
  - `random` (pengacakan data pada *stratified split*)
  - `re` (pembersihan teks dengan *regular expression*)
  - `collections` (`Counter`, `defaultdict` untuk perhitungan frekuensi kata dan kelas)

---

## 2. Alur Eksekusi Program

```text
PRDECT-ID Dataset.csv
        │
        ▼
[1] parse_args()               ──► Baca parameter CLI (alpha, test_size, min_freq, dll.)
        │
        ▼
[2] load_dataset()             ──► Muat Customer Review & Emotion + statistik data
        │
        ▼
[3] preprocess_corpus()        ──► Case folding, hapus simbol, normalisasi slang, stopword, tokenisasi
        │
        ▼
[4] stratified_train_test_split() ──► Bagi data latih (80%) & data uji (20%) per kelas
        │
        ▼
[5] MultinomialNaiveBayes.fit()   ──► Bangun vocabulary, hitung log-prior P(c) & log-likelihood P(w|c)
        │
        ▼
[6] MultinomialNaiveBayes.predict() ──► Prediksi kelas emosi pada data uji
        │
        ▼
[7] compute_metrics() &           ──► Hitung Accuracy, Precision, Recall, F1-Score, Confusion Matrix
    format_evaluation_report()
        │
        ▼
[8] get_top_words_per_class() &   ──► Tampilkan kata dominan tiap kelas & uji kalimat baru
    predict_one()
```

---

## 3. Rincian Struktur per Bagian

### A. Konfigurasi Default & Kamus Preprocessing (Baris 23–80)
| Komponen | Baris | Fungsi |
| :--- | :---: | :--- |
| `DEFAULT_DATASET_PATH` | 23 | Path default menuju file `PRDECT-ID Dataset.csv`. |
| `INDONESIAN_STOPWORDS` | 31 | Kumpulan kata hubung/umum Bahasa Indonesia yang dihapus saat *stopword removal*. Kata negasi (`tidak`, `bukan`, `jangan`, `belum`, `kurang`) sengaja **tidak** dimasukkan agar makna negatif tetap terjaga. |
| `SLANG_NORMALIZATION` | 52 | Kamus pemetaan kata tidak baku/singkatan ke bentuk baku (contoh: `yg` $\rightarrow$ `yang`, `gak`/`ga` $\rightarrow$ `tidak`, `bgt` $\rightarrow$ `banget`, `brg` $\rightarrow$ `barang`). |

---

### B. Bagian 1: Preprocessing Data (Baris 83–182)
| Fungsi | Baris | Deskripsi |
| :--- | :---: | :--- |
| `load_dataset(csv_path, text_col, label_col, deduplicate)` | 86 | Membaca CSV baris demi baris dengan `csv.DictReader`, melewati baris kosong, menghapus duplikat jika `deduplicate=True`, serta mengembalikan `(data, stats)`. |
| `clean_and_tokenize(text, use_normalization, use_stopwords)` | 122 | Melakukan *case folding* (`.lower()`), hapus URL, hapus angka/tanda baca/emoji (`[^a-z\s]`), tokenisasi `.split()`, normalisasi slang, dan filter stopword serta kata $\le 1$ huruf. |
| `preprocess_corpus(data, use_normalization, use_stopwords)` | 150 | Menerapkan `clean_and_tokenize()` ke seluruh dataset. |
| `stratified_train_test_split(data, test_size, seed)` | 158 | Membagi data latih dan data uji secara manual dengan menjaga proporsi setiap kelas emosi tetap seimbang (*stratified*). |
| `get_class_distribution(data)` | 179 | Menghitung jumlah sampel untuk masing-masing label kelas. |

---

### C. Bagian 2: Algoritma Multinomial Naive Bayes (Baris 185–283)
**Class:** `MultinomialNaiveBayes` (Baris 188)

| Method / Atribut | Deskripsi |
| :--- | :--- |
| `__init__(alpha=1.0, min_word_freq=1)` | Menyimpan hyperparameter *Laplace smoothing* (`alpha`) dan batas frekuensi kata minimum (`min_word_freq`). |
| `fit(train_data)` | 1. Membangun `self.vocab` dari kata yang muncul $\ge$ `min_word_freq`.<br>2. Menghitung `class_log_priors[c]` $= \ln\left(\frac{N_c}{N_{\text{total}}}\right)$.<br>3. Menghitung `word_log_likelihoods[c][w]` $= \ln\left(\frac{\text{count}(w, c) + \alpha}{\text{total\_kata}(c) + \alpha \cdot |V|}\right)$ serta `default_log_likelihoods[c]` untuk kata di vocabulary yang tidak muncul di kelas $c$. |
| `predict_one(tokens)` | Menghitung skor $\ln P(c) + \sum \ln P(w \mid c)$ untuk setiap kelas, lalu mengembalikan `(best_class, scores)`. |
| `predict(test_tokens_list)` | Memprediksi daftar dokumen uji secara berurutan. |
| `get_top_words_per_class(top_n=8)` | Mengambil `top_n` kata dengan probabilitas $P(w \mid c)$ tertinggi di setiap kelas untuk bahan analisis. |

---

### D. Bagian 3: Evaluasi Model (Baris 286–384)
| Fungsi | Baris | Deskripsi |
| :--- | :---: | :--- |
| `build_confusion_matrix(y_true, y_pred, labels)` | 289 | Membangun *confusion matrix* berukuran $5 \times 5$ dalam bentuk nested dictionary `matrix[aktual][prediksi]`. |
| `compute_metrics(y_true, y_pred, labels)` | 298 | Menghitung `Accuracy`, serta `Precision`, `Recall`, `F1-Score`, `Support` untuk tiap kelas, `Macro Avg`, dan `Weighted Avg` secara manual. |
| `format_evaluation_report(metrics, labels)` | 349 | Memformat tabel *Classification Report* dan *Confusion Matrix* agar rapi saat dicetak ke terminal. |

---

### E. Bagian 4: Program Utama (Baris 387–481)
| Fungsi | Baris | Deskripsi |
| :--- | :---: | :--- |
| `parse_args()` | 390 | Mendefinisikan argumen CLI untuk pengaturan parameter eksperimen. |
| `main()` | 405 | Menjalankan keseluruhan pipeline: cetak parameter $\rightarrow$ muat dataset $\rightarrow$ preprocessing $\rightarrow$ split data $\rightarrow$ latih model $\rightarrow$ evaluasi $\rightarrow$ tampilkan kata dominan $\rightarrow$ uji prediksi 5 kalimat ulasan baru. |

---

## 4. Daftar Parameter CLI (`parse_args`)

| Parameter | Default | Keterangan |
| :--- | :--- | :--- |
| `--dataset` | `PRDECT-ID Dataset.csv` | Path ke file dataset CSV |
| `--alpha` | `1.0` | Nilai *Laplace smoothing* ($\alpha$) |
| `--test-size` | `0.2` | Proporsi data uji (20%) |
| `--min-freq` | `2` | Frekuensi minimum kata untuk masuk vocabulary |
| `--seed` | `42` | *Random seed* untuk reproduksibilitas split data |
| `--no-stopwords` | `False` | Jika disertakan, *stopword removal* dinonaktifkan |
| `--no-normalization` | `False` | Jika disertakan, normalisasi slang dinonaktifkan |
| `--deduplicate` | `False` | Jika disertakan, teks ulasan duplikat dihapus |

### Contoh Perintah Eksekusi
```bash
# Setting default
python klasifikasi_emosi_nb.py

# Variasi tanpa stopword removal
python klasifikasi_emosi_nb.py --alpha 1.0 --no-stopwords

# Variasi alpha 0.5 dan min_freq 1
python klasifikasi_emosi_nb.py --alpha 0.5 --min-freq 1
```
