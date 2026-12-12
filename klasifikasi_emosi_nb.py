"""
Program Klasifikasi Emosi Ulasan Produk (PRDECT-ID) - Versi 1 File
Algoritma: Multinomial Naive Bayes (From Scratch / Tanpa Library ML)

Cara menjalankan:
    python klasifikasi_emosi_nb.py
    python klasifikasi_emosi_nb.py --alpha 0.5 --min-freq 1
    python klasifikasi_emosi_nb.py --alpha 1.0 --no-stopwords
"""

import argparse
import csv
import math
import os
import random
import re
from collections import Counter, defaultdict

# ==============================================================================
# KONFIGURASI DEFAULT & KAMUS PREPROCESSING
# ==============================================================================

DEFAULT_DATASET_PATH = os.path.join(
    "Product Reviews Dataset for Emotions Classification Tasks - Indonesian (PRDECT-ID) Dataset",
    "PRDECT-ID Dataset.csv",
)

# Daftar stopword Bahasa Indonesia umum.
# Kata negasi ("tidak", "bukan", "jangan", "belum", "kurang") sengaja
# TIDAK dihapus karena sangat menentukan emosi ulasan.
INDONESIAN_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan",
    "pada", "adalah", "juga", "saja", "karena", "atau", "sebagai", "oleh",
    "dalam", "akan", "sudah", "telah", "ada", "bisa", "dapat", "jadi",
    "lagi", "masih", "kalau", "jika", "bila", "agar", "supaya", "tapi",
    "tetapi", "namun", "melainkan", "sedangkan", "serta", "pun", "nya",
    "ku", "mu", "saya", "aku", "kami", "kita", "kamu", "anda", "dia",
    "mereka", "ia", "beliau", "para", "tersebut", "hal", "saat", "ketika",
    "waktu", "seperti", "hingga", "sampai", "bahwa", "sehingga", "maka",
    "lalu", "kemudian", "setelah", "sebelum", "selama", "antara", "tentang",
    "mengenai", "terhadap", "atas", "bawah", "depan", "belakang", "luar",
    "sini", "situ", "sana", "mana", "apa", "siapa", "mengapa", "kenapa",
    "bagaimana", "berapa", "kapan", "ya", "yah", "iya", "deh", "sih",
    "dong", "kok", "kan", "nih", "tuh", "lah", "kah", "buat", "sama",
    "banget", "sangat", "sekali", "lebih", "paling", "cuma", "hanya",
    "memang", "emang", "kali", "semua", "tiap", "setiap", "beberapa",
    "banyak", "sedikit", "lain", "sendiri", "terus", "langsung", "baru",
    "udah", "sdh", "udh", "aja", "doang", "lg",
}

# Kamus normalisasi kata slang / singkatan ulasan e-commerce
SLANG_NORMALIZATION = {
    "yg": "yang", "dgn": "dengan", "utk": "untuk", "krn": "karena",
    "klo": "kalau", "kl": "kalau", "tp": "tapi", "tpi": "tapi",
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "tdk": "tidak",
    "nggak": "tidak", "ngga": "tidak", "enggak": "tidak", "blm": "belum",
    "bgt": "banget", "bngt": "banget", "bgus": "bagus", "bgs": "bagus",
    "mantab": "mantap", "mantabbb": "mantap", "mantul": "mantap",
    "ok": "oke", "okey": "oke", "sip": "bagus", "cpt": "cepat",
    "cepet": "cepat", "cpet": "cepat", "lmyn": "lumayan", "pke": "pakai",
    "pake": "pakai", "brg": "barang", "brng": "barang", "dtg": "datang",
    "nyampe": "sampai", "sampe": "sampai", "smpe": "sampai",
    "trmksh": "terimakasih", "trimakasih": "terimakasih",
    "makasih": "terimakasih", "mksih": "terimakasih", "thx": "terimakasih",
    "thanks": "terimakasih", "rekomen": "rekomendasi",
    "recommended": "rekomendasi", "rekomended": "rekomendasi",
    "ori": "original", "kw": "palsu", "jg": "juga", "jga": "juga",
    "sm": "sama", "ama": "sama", "dr": "dari", "dri": "dari", "pd": "pada",
    "sy": "saya", "ak": "aku", "aq": "aku", "gw": "saya", "gue": "saya",
    "ane": "saya", "gan": "penjual", "min": "penjual", "seller": "penjual",
    "seler": "penjual", "pelapak": "penjual", "toko": "penjual",
    "respon": "respons", "responsif": "respons", "fast": "cepat",
    "good": "bagus", "nice": "bagus", "best": "terbaik", "bad": "buruk",
    "poor": "buruk", "kecewaa": "kecewa", "mengecewakan": "kecewa",
    "ancur": "hancur", "patah": "rusak", "cacat": "rusak",
    "bener": "benar", "bnr": "benar", "bgtu": "begitu", "gt": "begitu",
    "gpp": "tidak apa", "smg": "semoga", "smoga": "semoga",
    "alhamdulillah": "syukur", "alhamdulilah": "syukur",
}


# ==============================================================================
# BAGIAN 1: PREPROCESSING DATA
# ==============================================================================

def load_dataset(csv_path, text_col="Customer Review", label_col="Emotion", deduplicate=False):
    """Membaca file CSV dan mengambil kolom teks serta label secara manual."""
    data = []
    seen_texts = set()
    total_raw = 0
    skipped_empty = 0
    duplicates_removed = 0

    with open(csv_path, mode="r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            total_raw += 1
            text = row.get(text_col, "").strip()
            label = row.get(label_col, "").strip()

            if not text or not label:
                skipped_empty += 1
                continue

            if deduplicate:
                if text in seen_texts:
                    duplicates_removed += 1
                    continue
                seen_texts.add(text)

            data.append((text, label))

    stats = {
        "total_raw": total_raw,
        "skipped_empty": skipped_empty,
        "duplicates_removed": duplicates_removed,
        "total_used": len(data),
    }
    return data, stats


def clean_and_tokenize(text, use_normalization=True, use_stopwords=True):
    """Membersihkan teks (case folding, hapus simbol/angka, normalisasi, stopword) lalu tokenisasi."""
    # 1. Case folding ke huruf kecil
    text = text.lower()
    # 2. Hapus URL
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # 3. Hapus angka, tanda baca, dan emoji (sisakan huruf a-z dan spasi)
    text = re.sub(r"[^a-z\s]", " ", text)
    # 4. Pecah menjadi daftar kata (token)
    tokens = text.split()

    # 5. Normalisasi kata slang/singkatan
    if use_normalization:
        normalized_tokens = []
        for token in tokens:
            mapped = SLANG_NORMALIZATION.get(token, token)
            normalized_tokens.extend(mapped.split())
        tokens = normalized_tokens

    # 6. Hapus stopword dan token 1 huruf
    if use_stopwords:
        tokens = [t for t in tokens if t not in INDONESIAN_STOPWORDS and len(t) > 1]
    else:
        tokens = [t for t in tokens if len(t) > 1]

    return tokens


def preprocess_corpus(data, use_normalization=True, use_stopwords=True):
    """Menjalankan preprocessing ke seluruh dataset."""
    return [
        (clean_and_tokenize(text, use_normalization, use_stopwords), label)
        for text, label in data
    ]


def stratified_train_test_split(data, test_size=0.2, seed=42):
    """Membagi data train dan test secara manual dengan menjaga proporsi setiap kelas."""
    rng = random.Random(seed)
    grouped_by_label = defaultdict(list)

    for item in data:
        grouped_by_label[item[1]].append(item)

    train_data, test_data = [], []
    for _, items in grouped_by_label.items():
        items_copy = list(items)
        rng.shuffle(items_copy)
        n_test = max(1, int(round(len(items_copy) * test_size)))
        test_data.extend(items_copy[:n_test])
        train_data.extend(items_copy[n_test:])

    rng.shuffle(train_data)
    rng.shuffle(test_data)
    return train_data, test_data


def get_class_distribution(data):
    """Menghitung jumlah sampel per kelas."""
    return dict(Counter(label for _, label in data))


# ==============================================================================
# BAGIAN 2: ALGORITMA MULTINOMIAL NAIVE BAYES (FROM SCRATCH)
# ==============================================================================

class MultinomialNaiveBayes:
    """
    Implementasi manual Multinomial Naive Bayes:
        log P(c | d) ∝ log P(c) + ∑ log P(w | c)
    dengan Laplace Smoothing:
        P(w | c) = (count(w, c) + alpha) / (total_kata_kelas_c + alpha * |V|)
    """

    def __init__(self, alpha=1.0, min_word_freq=1):
        self.alpha = alpha
        self.min_word_freq = min_word_freq
        self.classes = []
        self.class_log_priors = {}
        self.word_log_likelihoods = {}
        self.default_log_likelihoods = {}
        self.vocab = set()
        self.total_words_per_class = {}

    def fit(self, train_data):
        """Melatih model dengan menghitung prior dan likelihood dari data latih."""
        total_docs = len(train_data)
        if total_docs == 0:
            raise ValueError("Data latih tidak boleh kosong.")

        # Bangun vocabulary berdasarkan min_word_freq
        global_word_counts = Counter()
        for tokens, _ in train_data:
            global_word_counts.update(tokens)

        self.vocab = {
            word for word, count in global_word_counts.items()
            if count >= self.min_word_freq
        }
        vocab_size = len(self.vocab)

        # Hitung frekuensi dokumen dan kata per kelas
        class_doc_counts = Counter()
        word_counts_per_class = defaultdict(Counter)
        self.total_words_per_class = defaultdict(int)

        for tokens, label in train_data:
            class_doc_counts[label] += 1
            for token in tokens:
                if token in self.vocab:
                    word_counts_per_class[label][token] += 1
                    self.total_words_per_class[label] += 1

        self.classes = sorted(class_doc_counts.keys())

        # Hitung log-prior P(c) dan log-likelihood P(w | c)
        for cls in self.classes:
            self.class_log_priors[cls] = math.log(class_doc_counts[cls] / total_docs)
            denominator = self.total_words_per_class[cls] + self.alpha * vocab_size
            self.default_log_likelihoods[cls] = math.log(self.alpha / denominator)

            self.word_log_likelihoods[cls] = {}
            for word, count in word_counts_per_class[cls].items():
                self.word_log_likelihoods[cls][word] = math.log(
                    (count + self.alpha) / denominator
                )

    def predict_one(self, tokens):
        """Memprediksi kelas emosi dari satu dokumen (list of tokens)."""
        scores = {}
        for cls in self.classes:
            score = self.class_log_priors[cls]
            cls_likelihoods = self.word_log_likelihoods[cls]
            default_ll = self.default_log_likelihoods[cls]

            for token in tokens:
                if token in self.vocab:
                    score += cls_likelihoods.get(token, default_ll)

            scores[cls] = score

        best_class = max(scores, key=scores.get)
        return best_class, scores

    def predict(self, test_tokens_list):
        """Memprediksi daftar dokumen."""
        return [self.predict_one(tokens)[0] for tokens in test_tokens_list]

    def get_top_words_per_class(self, top_n=8):
        """Mengambil top_n kata dengan probabilitas tertinggi pada tiap kelas."""
        top_words = {}
        for cls in self.classes:
            sorted_words = sorted(
                self.word_log_likelihoods[cls].items(),
                key=lambda item: item[1],
                reverse=True,
            )
            top_words[cls] = [
                (word, math.exp(log_prob)) for word, log_prob in sorted_words[:top_n]
            ]
        return top_words


# ==============================================================================
# BAGIAN 3: EVALUASI MODEL (FROM SCRATCH)
# ==============================================================================

def build_confusion_matrix(y_true, y_pred, labels):
    """Membuat confusion matrix manual dalam bentuk dictionary bersarang."""
    matrix = {actual: {pred: 0 for pred in labels} for actual in labels}
    for actual, pred in zip(y_true, y_pred):
        if actual in matrix and pred in matrix[actual]:
            matrix[actual][pred] += 1
    return matrix


def compute_metrics(y_true, y_pred, labels):
    """Menghitung Accuracy, Precision, Recall, F1-Score, Macro Avg, dan Weighted Avg."""
    matrix = build_confusion_matrix(y_true, y_pred, labels)
    total = len(y_true)
    correct = sum(1 for a, p in zip(y_true, y_pred) if a == p)
    accuracy = correct / total if total > 0 else 0.0

    per_class = {}
    for cls in labels:
        tp = matrix[cls][cls]
        fp = sum(matrix[other][cls] for other in labels if other != cls)
        fn = sum(matrix[cls][other] for other in labels if other != cls)
        support = sum(matrix[cls].values())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        per_class[cls] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support,
        }

    num_classes = len(labels)
    macro_avg = {
        "precision": sum(per_class[c]["precision"] for c in labels) / num_classes,
        "recall": sum(per_class[c]["recall"] for c in labels) / num_classes,
        "f1_score": sum(per_class[c]["f1_score"] for c in labels) / num_classes,
    }
    weighted_avg = {
        "precision": sum(per_class[c]["precision"] * per_class[c]["support"] for c in labels) / total if total else 0.0,
        "recall": sum(per_class[c]["recall"] * per_class[c]["support"] for c in labels) / total if total else 0.0,
        "f1_score": sum(per_class[c]["f1_score"] * per_class[c]["support"] for c in labels) / total if total else 0.0,
    }

    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "confusion_matrix": matrix,
        "per_class": per_class,
        "macro_avg": macro_avg,
        "weighted_avg": weighted_avg,
    }


def format_evaluation_report(metrics, labels):
    """Memformat laporan hasil evaluasi dan confusion matrix."""
    lines = [
        f"Accuracy: {metrics['accuracy'] * 100:.2f}% ({metrics['correct']}/{metrics['total']} prediksi benar)",
        "",
        "=== Classification Report ===",
    ]
    header = f"{'Kelas':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}"
    lines.append(header)
    lines.append("-" * len(header))

    for cls in labels:
        m = metrics["per_class"][cls]
        lines.append(
            f"{cls:<12} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1_score']:>10.4f} {m['support']:>10d}"
        )

    lines.append("-" * len(header))
    for avg_name, avg_key in [("Macro Avg", "macro_avg"), ("Weighted Avg", "weighted_avg")]:
        avg = metrics[avg_key]
        lines.append(
            f"{avg_name:<12} {avg['precision']:>10.4f} {avg['recall']:>10.4f} {avg['f1_score']:>10.4f} {metrics['total']:>10d}"
        )

    lines.append("")
    lines.append("=== Confusion Matrix (Baris = Aktual, Kolom = Prediksi) ===")
    cm = metrics["confusion_matrix"]
    cm_header = f"{'Aktual \\ Pred':<14} " + " ".join(f"{lbl:>9}" for lbl in labels)
    lines.append(cm_header)
    lines.append("-" * len(cm_header))
    for actual in labels:
        row_vals = " ".join(f"{cm[actual][pred]:>9d}" for pred in labels)
        lines.append(f"{actual:<14} {row_vals}")

    return "\n".join(lines)


# ==============================================================================
# BAGIAN 4: PROGRAM UTAMA
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Klasifikasi Emosi PRDECT-ID dengan Multinomial Naive Bayes (From Scratch)"
    )
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-stopwords", action="store_true")
    parser.add_argument("--no-normalization", action="store_true")
    parser.add_argument("--deduplicate", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    use_stopwords = not args.no_stopwords
    use_normalization = not args.no_normalization

    print("=" * 65)
    print("KLASIFIKASI EMOSI ULASAN PRODUK (PRDECT-ID)")
    print("Algoritma: Multinomial Naive Bayes (From Scratch)")
    print("=" * 65)

    print("\n[1] Setting Parameter:")
    print(f"  - Dataset           : {args.dataset}")
    print(f"  - Target Label      : Emotion")
    print(f"  - Laplace Alpha     : {args.alpha}")
    print(f"  - Min Word Freq     : {args.min_freq}")
    print(f"  - Test Size         : {args.test_size * 100:.0f}%")
    print(f"  - Random Seed       : {args.seed}")
    print(f"  - Stopword Removal  : {use_stopwords}")
    print(f"  - Slang Normalisasi : {use_normalization}")
    print(f"  - Hapus Duplikat    : {args.deduplicate}")

    raw_data, load_stats = load_dataset(
        args.dataset, text_col="Customer Review", label_col="Emotion", deduplicate=args.deduplicate
    )
    print("\n[2] Statistik Pemuatan Dataset:")
    print(f"  - Total baris mentah : {load_stats['total_raw']}")
    print(f"  - Baris kosong       : {load_stats['skipped_empty']}")
    print(f"  - Duplikat dihapus   : {load_stats['duplicates_removed']}")
    print(f"  - Total data dipakai : {load_stats['total_used']}")
    print(f"  - Distribusi kelas   : {get_class_distribution(raw_data)}")

    processed_data = preprocess_corpus(
        raw_data, use_normalization=use_normalization, use_stopwords=use_stopwords
    )
    print("\n[3] Contoh Hasil Preprocessing:")
    for idx in range(min(2, len(raw_data))):
        raw_text, label = raw_data[idx]
        tokens, _ = processed_data[idx]
        print(f"  Contoh {idx + 1} (Label: {label})")
        print(f"    Asli   : {raw_text[:90]}{'...' if len(raw_text) > 90 else ''}")
        print(f"    Tokens : {tokens[:15]}{'...' if len(tokens) > 15 else ''}")

    train_data, test_data = stratified_train_test_split(
        processed_data, test_size=args.test_size, seed=args.seed
    )
    print("\n[4] Pembagian Data (Stratified Split):")
    print(f"  - Data Latih (Train) : {len(train_data)} ({get_class_distribution(train_data)})")
    print(f"  - Data Uji (Test)    : {len(test_data)} ({get_class_distribution(test_data)})")

    model = MultinomialNaiveBayes(alpha=args.alpha, min_word_freq=args.min_freq)
    model.fit(train_data)
    print("\n[5] Ringkasan Model Terlatih:")
    print(f"  - Jumlah kelas       : {len(model.classes)} {model.classes}")
    print(f"  - Ukuran Vocabulary  : {len(model.vocab)} kata unik")

    x_test = [tokens for tokens, _ in test_data]
    y_test = [label for _, label in test_data]
    y_pred = model.predict(x_test)

    metrics = compute_metrics(y_test, y_pred, model.classes)
    print("\n[6] Hasil Evaluasi pada Data Uji:")
    print(format_evaluation_report(metrics, model.classes))

    print("\n[7] Top 8 Kata Dominan per Kelas Emosi:")
    top_words = model.get_top_words_per_class(top_n=8)
    for cls in model.classes:
        words_str = ", ".join(f"{w} ({p:.4f})" for w, p in top_words[cls])
        print(f"  - {cls:<8}: {words_str}")

    sample_reviews = [
        "Barang bagus banget, pengiriman cepat dan penjual sangat ramah!",
        "Kecewa sekali, baru dipakai seminggu sudah rusak dan tidak bisa nyala.",
        "Takut barangnya palsu karena kemasannya penyok dan segelnya sudah terbuka.",
        "Parah banget toko ini, pesan warna hitam dikirim warna merah tanpa konfirmasi!",
        "Suka banget sama kualitas bahannya, lembut dan nyaman dipakai setiap hari.",
    ]
    print("\n[8] Uji Prediksi Kalimat Ulasan Baru:")
    for text in sample_reviews:
        tokens = clean_and_tokenize(text, use_normalization=use_normalization, use_stopwords=use_stopwords)
        pred_label, _ = model.predict_one(tokens)
        print(f"  - Ulasan   : \"{text}\"")
        print(f"    Prediksi : {pred_label}")


if __name__ == "__main__":
    main()
