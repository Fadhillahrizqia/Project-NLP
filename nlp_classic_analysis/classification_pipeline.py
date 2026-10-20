

import os
import re
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # supaya bisa simpan gambar tanpa perlu jendela GUI
import matplotlib.pyplot as plt

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report, accuracy_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
)
from gensim.models import Word2Vec

from preprocessing_tfidf_embedding import (
    load_dataset, ensure_nltk_data, INDONESIAN_STOPWORDS, PAPERS_DIR, SCRIPT_DIR,
)

# ---------------------------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------------------------
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output_dengan_referensi9")
RANDOM_STATE = 42

CHUNK_WORDS = 60         # jumlah kata per chunk (tiap chunk = 1 sampel, setara 2-4 kalimat)
MIN_CHUNK_WORDS = 30     # chunk terakhir yang terlalu pendek dibuang
MIN_TOKENS = 12          # sampel dengan token < ini setelah cleaning dibuang

# Kalau ada paper yang ingin dikeluarkan dari analisis (misal paper beda topik),
# tulis nama filenya di sini, contoh: EXCLUDE_FILES = ["referensi 9.pdf"]
EXCLUDE_FILES = []

# Parameter TF-IDF (mengikuti contoh dosen)
MAX_FEATURES = 5000
MIN_DF = 3
MAX_DF = 0.85
NGRAM_RANGE = (1, 2)


# ---------------------------------------------------------------------------
# DATA NLTK TAMBAHAN (untuk lemmatization & POS tagging)
# ---------------------------------------------------------------------------
def ensure_extra_nltk_data():
    needed = {
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
        "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
    }
    for pkg, path in needed.items():
        try:
            nltk.data.find(path)
        except LookupError:
            print(f"[SETUP] Mengunduh data NLTK: {pkg}...")
            nltk.download(pkg, quiet=True)


# ---------------------------------------------------------------------------
# 1. PENGUMPULAN DATASET
# ---------------------------------------------------------------------------
def strip_reference_section(text: str) -> str:
    """Buang bagian Daftar Pustaka di akhir paper (dicari dari heading terakhir)."""
    matches = list(re.finditer(
        r"\b(References?|REFERENCES?|Daftar Pustaka|DAFTAR PUSTAKA|Bibliography|BIBLIOGRAPHY)\b", text
    ))
    if not matches:
        return text
    last = matches[-1]
    if last.start() > len(text) * 0.5:   # heading daftar pustaka harus ada di paruh akhir
        return text[:last.start()]
    return text


def is_reference_chunk(text: str) -> bool:
    """Heuristik sisa: buang chunk yang masih terlihat seperti daftar pustaka."""
    bracket_citations = len(re.findall(r"\[\d{1,3}\]", text))
    year_parens = len(re.findall(r"\(\d{4}\)", text))
    et_al_count = len(re.findall(r"\bet al\.?\b", text, re.IGNORECASE))
    doi_count = len(re.findall(r"\bdoi\s*:", text, re.IGNORECASE))
    pp_count = len(re.findall(r"\bpp\.\s*\d", text))
    vol_count = len(re.findall(r"\bvol\.\s*\d", text, re.IGNORECASE))
    ieee_signal = doi_count >= 1 or pp_count >= 2 or vol_count >= 2
    return bracket_citations >= 3 and (year_parens >= 2 or et_al_count >= 2 or ieee_signal)


def make_chunks(text: str) -> list:
    words = text.split()
    chunks = []
    for i in range(0, len(words), CHUNK_WORDS):
        piece = words[i:i + CHUNK_WORDS]
        if len(piece) >= MIN_CHUNK_WORDS:
            chunks.append(" ".join(piece))
    return chunks


def build_dataset(raw_dataset: dict) -> pd.DataFrame:
    records = []
    for fname, text in raw_dataset.items():
        if fname in EXCLUDE_FILES:
            print(f"[DATASET] Dilewati (EXCLUDE_FILES): {fname}")
            continue
        text = strip_reference_section(text)
        for idx, chunk in enumerate(make_chunks(text)):
            if is_reference_chunk(chunk):
                continue
            records.append({
                "paper": os.path.splitext(fname)[0],
                "chunk_id": idx,
                "text_raw": chunk,
            })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 2. PRE-PROCESSING
# ---------------------------------------------------------------------------
STOP_WORDS = None
LEMMATIZER = None
STEMMER = None


def init_preprocessing_tools():
    global STOP_WORDS, LEMMATIZER, STEMMER
    STOP_WORDS = set(stopwords.words("english")) | INDONESIAN_STOPWORDS
    LEMMATIZER = WordNetLemmatizer()
    STEMMER = PorterStemmer()


def preprocess_steps(text: str) -> dict:
    """
    Tahapan preprocessing
      1. Lowercasing
      2. Hapus URL
      3. Hapus angka & karakter khusus
      4. Tokenisasi
      5. Stopword removal (Inggris + Indonesia) & hapus token < 3 huruf
      6. Lemmatization   -> dipakai sebagai fitur (token tetap terbaca/interpretable)
      7. Stemming        -> hanya ditampilkan sebagai contoh pembanding
    Langkah khusus media sosial pada contoh dosen (hapus mention/RT, ganti emoji,
    normalisasi slang/singkatan) tidak relevan untuk korpus paper jurnal.
    """
    lower = text.lower()
    no_url = re.sub(r"http\S+|www\S+", " ", lower)
    clean = re.sub(r"[^a-z\s]", " ", no_url)
    clean = re.sub(r"\s+", " ", clean).strip()
    tokens = word_tokenize(clean)
    no_stop = [t for t in tokens if t not in STOP_WORDS and len(t) >= 3]
    lemmas = [LEMMATIZER.lemmatize(t) for t in no_stop]
    stems = [STEMMER.stem(t) for t in no_stop]
    return {"clean": clean, "tokens": tokens, "no_stop": no_stop, "lemmas": lemmas, "stems": stems}


def pos_tag_sample(text: str, max_tokens: int = 12) -> str:
    """Contoh POS tagging pada kalimat pertama sebuah teks (hanya demonstrasi)."""
    try:
        first_sentence = sent_tokenize(text)[0]
        tags = nltk.pos_tag(word_tokenize(first_sentence))[:max_tokens]
        return " ".join(f"{w}/{t}" for w, t in tags)
    except Exception as e:  # noqa
        return f"(POS tagging dilewati: {e})"


# ---------------------------------------------------------------------------
# EVALUASI
# ---------------------------------------------------------------------------
def evaluate(model, X, y_true, split_name: str, label_encoder=None) -> dict:
    y_pred = model.predict(X)
    if label_encoder is not None:          # model dilatih dengan label angka -> kembalikan ke nama paper
        y_pred = label_encoder.inverse_transform(y_pred)
    return {
        "split": split_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "y_pred": y_pred,
        "report": classification_report(y_true, y_pred, zero_division=0),
    }


def save_confusion_matrix(y_true, y_pred, labels, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=30)
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(path, title, info_lines, val_res, test_res):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{title}\n{'=' * len(title)}\n")
        for line in info_lines:
            f.write(line + "\n")
        for res in (val_res, test_res):
            f.write(f"\n--- Hasil pada data {res['split'].upper()} ---\n")
            f.write(f"Accuracy : {res['accuracy']:.4f}\n")
            f.write(f"Macro F1 : {res['macro_f1']:.4f}\n\n")
            f.write(res["report"])


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ensure_nltk_data()
    ensure_extra_nltk_data()
    init_preprocessing_tools()

    # ======================= 1. PENGUMPULAN DATASET ==========================
    print("=== 1. PENGUMPULAN DATASET ===")
    raw_dataset = load_dataset(PAPERS_DIR)
    if not raw_dataset:
        print("[STOP] Tidak ada paper ditemukan di folder papers/.")
        return

    df = build_dataset(raw_dataset)

    # ======================= 2. PRE-PROCESSING ===============================
    print("\n=== 2. PRE-PROCESSING ===")
    processed = df["text_raw"].apply(preprocess_steps)
    df["text_clean"] = processed.apply(lambda d: " ".join(d["lemmas"]))
    df["tokens"] = processed.apply(lambda d: d["lemmas"])
    df["n_tokens"] = df["tokens"].apply(len)
    df = df[df["n_tokens"] >= MIN_TOKENS].reset_index(drop=True)

    n_per_class = df["paper"].value_counts().sort_index()
    print(f"Total sampel (chunk) setelah cleaning: {len(df)}")
    print(n_per_class.to_string())

    summary_rows = [{"paper": p, "jumlah_sampel_chunk": int(n),
                     "rata2_token_per_sampel": round(float(df[df.paper == p]["n_tokens"].mean()), 1)}
                    for p, n in n_per_class.items()]
    pd.DataFrame(summary_rows).to_csv(os.path.join(OUTPUT_DIR, "A_dataset_summary.csv"), index=False)

    # Contoh before/after preprocessing: ambil 1 chunk pertama dari 3 paper berbeda
    examples = []
    for paper in df["paper"].unique()[:3]:
        row = df[df["paper"] == paper].iloc[0]
        steps = preprocess_steps(row["text_raw"])
        examples.append({
            "paper": paper,
            "0_teks_asli": row["text_raw"][:250],
            "1_setelah_cleaning(lowercase,hapus URL/angka/simbol)": steps["clean"][:250],
            "2_setelah_stopword_removal": " ".join(steps["no_stop"][:20]),
            "3_setelah_lemmatization(dipakai sbg fitur)": " ".join(steps["lemmas"][:20]),
            "4_contoh_stemming(pembanding)": " ".join(steps["stems"][:20]),
            "5_contoh_POS_tagging": pos_tag_sample(row["text_raw"]),
        })
    pd.DataFrame(examples).to_csv(os.path.join(OUTPUT_DIR, "B_preprocessing_examples.csv"), index=False)
    print("Contoh before/after preprocessing tersimpan (B_preprocessing_examples.csv).")

    # ======================= SPLIT TRAIN / VAL / TEST ========================
    y = df["paper"].values
    idx_all = np.arange(len(df))
    try:
        idx_train, idx_temp = train_test_split(idx_all, test_size=0.30, random_state=RANDOM_STATE, stratify=y)
        idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y[idx_temp])
    except ValueError:
        print("[PERINGATAN] Stratified split gagal (ada kelas terlalu sedikit), pakai split acak biasa.")
        idx_train, idx_temp = train_test_split(idx_all, test_size=0.30, random_state=RANDOM_STATE)
        idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=RANDOM_STATE)

    y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]
    labels = sorted(df["paper"].unique())
    print(f"\nPembagian data: Train={len(idx_train)} | Validation={len(idx_val)} | Test={len(idx_test)}")

    comparison = []

    # ============ 3. TF-IDF + ALGORITMA MACHINE LEARNING (LOGISTIC REGRESSION) ============
    print("\n=== 3. TF-IDF + Logistic Regression (Machine Learning) ===")
    tfidf = TfidfVectorizer(
        max_features=MAX_FEATURES, min_df=MIN_DF, max_df=MAX_DF, ngram_range=NGRAM_RANGE,
        sublinear_tf=True, norm="l2", smooth_idf=True, strip_accents="unicode", analyzer="word",
    )
    texts = df["text_clean"].values
    X_train = tfidf.fit_transform(texts[idx_train])   # fit HANYA di data train
    X_val = tfidf.transform(texts[idx_val])
    X_test = tfidf.transform(texts[idx_test])
    print(f"Matriks TF-IDF train: {X_train.shape} (sampel x fitur)")

    logreg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    logreg.fit(X_train, y_train)
    val_ml = evaluate(logreg, X_val, y_val, "validation")
    test_ml = evaluate(logreg, X_test, y_test, "test")
    print(f"Validation  -> Accuracy {val_ml['accuracy']:.4f} | Macro F1 {val_ml['macro_f1']:.4f}")
    print(f"Test        -> Accuracy {test_ml['accuracy']:.4f} | Macro F1 {test_ml['macro_f1']:.4f}")

    write_report(
        os.path.join(OUTPUT_DIR, "C_tfidf_logreg_report.txt"),
        "TF-IDF + Logistic Regression (Machine Learning)",
        [f"Jumlah fitur TF-IDF: {X_train.shape[1]}", f"Train/Val/Test: {len(idx_train)}/{len(idx_val)}/{len(idx_test)}"],
        val_ml, test_ml,
    )
    save_confusion_matrix(y_test, test_ml["y_pred"], labels, "TF-IDF + Logistic Regression (data test)",
                          os.path.join(OUTPUT_DIR, "C_tfidf_logreg_confusion.png"))

    # Kata paling berpengaruh per kelas (interpretasi model, berguna untuk laporan)
    feature_names = tfidf.get_feature_names_out()
    top_rows = []
    for i, cls in enumerate(logreg.classes_):
        top_idx = np.argsort(logreg.coef_[i])[::-1][:8]
        top_rows.append({"paper": cls, "top_8_fitur_tfidf": ", ".join(feature_names[j] for j in top_idx)})
    pd.DataFrame(top_rows).to_csv(os.path.join(OUTPUT_DIR, "C_top_features_per_paper.csv"), index=False)

    comparison.append({"representasi": "TF-IDF", "algoritma": "Logistic Regression (ML)",
                       "val_accuracy": val_ml["accuracy"], "val_macro_f1": val_ml["macro_f1"],
                       "test_accuracy": test_ml["accuracy"], "test_macro_f1": test_ml["macro_f1"]})

    # ============ 4. WORD EMBEDDING + ALGORITMA DEEP LEARNING (MLP NEURAL NETWORK) ============
    print("\n=== 4. Word2Vec + MLP Neural Network (Deep Learning) ===")
    sentences = df["tokens"].tolist()
    w2v = Word2Vec(sentences=sentences, vector_size=100, window=5, min_count=2, sg=1,
                   negative=10, epochs=30, workers=1, seed=RANDOM_STATE)
    print(f"Word2Vec selesai dilatih. Ukuran kosakata: {len(w2v.wv)} kata")

    def doc_vector(tokens):
        vecs = [w2v.wv[t] for t in tokens if t in w2v.wv]
        return np.mean(vecs, axis=0) if vecs else np.zeros(w2v.vector_size)

    doc_vectors = np.vstack([doc_vector(t) for t in sentences])   # 1 vektor (rata-rata) per sampel
    scaler = StandardScaler().fit(doc_vectors[idx_train])
    Xw_train = scaler.transform(doc_vectors[idx_train])
    Xw_val = scaler.transform(doc_vectors[idx_val])
    Xw_test = scaler.transform(doc_vectors[idx_test])

    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64), activation="relu", solver="adam", alpha=1e-3,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
        max_iter=500, random_state=RANDOM_STATE,
    )
    # MLP dilatih dengan label angka (lebih kompatibel antar versi scikit-learn)
    label_enc = LabelEncoder().fit(labels)
    mlp.fit(Xw_train, label_enc.transform(y_train))
    val_dl = evaluate(mlp, Xw_val, y_val, "validation", label_encoder=label_enc)
    test_dl = evaluate(mlp, Xw_test, y_test, "test", label_encoder=label_enc)
    print(f"Validation  -> Accuracy {val_dl['accuracy']:.4f} | Macro F1 {val_dl['macro_f1']:.4f}")
    print(f"Test        -> Accuracy {test_dl['accuracy']:.4f} | Macro F1 {test_dl['macro_f1']:.4f}")

    write_report(
        os.path.join(OUTPUT_DIR, "D_word2vec_mlp_report.txt"),
        "Word2Vec + MLP Neural Network (Deep Learning)",
        [f"Dimensi embedding: {w2v.vector_size}", "Arsitektur MLP: input(100) -> Dense(128, ReLU) -> Dense(64, ReLU) -> Softmax",
         f"Train/Val/Test: {len(idx_train)}/{len(idx_val)}/{len(idx_test)}"],
        val_dl, test_dl,
    )
    save_confusion_matrix(y_test, test_dl["y_pred"], labels, "Word2Vec + MLP (data test)",
                          os.path.join(OUTPUT_DIR, "D_word2vec_mlp_confusion.png"))

    comparison.append({"representasi": "Word2Vec (rata-rata per sampel)", "algoritma": "MLP Neural Network (DL)",
                       "val_accuracy": val_dl["accuracy"], "val_macro_f1": val_dl["macro_f1"],
                       "test_accuracy": test_dl["accuracy"], "test_macro_f1": test_dl["macro_f1"]})

    # ======================= RINGKASAN PERBANDINGAN ==========================
    comp_df = pd.DataFrame(comparison).round(4)
    comp_df.to_csv(os.path.join(OUTPUT_DIR, "E_summary_comparison.csv"), index=False)
    print("\n=== RINGKASAN PERBANDINGAN ===")
    print(comp_df.to_string(index=False))
    print(f"\n[SELESAI] Semua hasil tersimpan di folder: {OUTPUT_DIR}")
    print("File: A_dataset_summary.csv, B_preprocessing_examples.csv, C_*, D_*, E_summary_comparison.csv")


if __name__ == "__main__":
    main()
