

import os
import re
import json
import pandas as pd
from pypdf import PdfReader

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec

# Hitung path berdasarkan LOKASI FILE SCRIPT INI, bukan posisi terminal saat ini.
# Ini supaya script tetap bisa menemukan folder papers/ dengan benar,
# tidak peduli dari folder mana kamu menjalankan perintah python-nya.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PAPERS_DIR = os.path.join(SCRIPT_DIR, "..", "papers")   # folder PDF yang sama dengan agent utama
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
TOP_N_KEYWORDS = 15

# Daftar stopword Bahasa Indonesia dasar (manual, karena korpus kita campur ID/EN
# dan NLTK tidak punya stopword Indonesia bawaan yang lengkap)
INDONESIAN_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk", "pada",
    "adalah", "atau", "juga", "akan", "dapat", "tidak", "sudah", "telah", "oleh",
    "sebagai", "dalam", "karena", "serta", "para", "secara", "antara", "maka",
    "namun", "tersebut", "bahwa", "jika", "saat", "kami", "kita", "mereka", "ia",
    "nya", "yaitu", "yakni", "lebih", "sangat", "bisa", "hanya", "masih", "saja",
}


def ensure_nltk_data():
    """Download data NLTK yang dibutuhkan (sekali saja, lalu tersimpan lokal)."""
    for pkg in ["punkt", "punkt_tab", "stopwords"]:
        try:
            nltk.data.find(f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}")
        except LookupError:
            print(f"[SETUP] Mengunduh data NLTK: {pkg}...")
            nltk.download(pkg, quiet=True)


# ---------------------------------------------------------------------------
# 1. KUMPULKAN DATASET
# ---------------------------------------------------------------------------
def load_dataset(folder_path: str) -> dict:
    """Baca semua PDF di folder, gabungkan tiap paper jadi satu string utuh."""
    dataset = {}
    if not os.path.exists(folder_path):
        print(f"[ERROR] Folder '{folder_path}' tidak ditemukan.")
        return dataset

    for filename in sorted(os.listdir(folder_path)):
        if filename.lower().endswith(".pdf"):
            path = os.path.join(folder_path, filename)
            print(f"[DATASET] Membaca: {filename}")
            reader = PdfReader(path)
            full_text = " ".join(page.extract_text() or "" for page in reader.pages)
            dataset[filename] = full_text

    print(f"[DATASET] Total {len(dataset)} paper berhasil dikumpulkan.\n")
    return dataset


# ---------------------------------------------------------------------------
# 2. PRE-PROCESSING
# ---------------------------------------------------------------------------
def preprocess_text(text: str) -> list:
    """
    Tahapan preprocessing klasik:
    1. Lowerccasing
    2. Hapus URL
    3. Hapus angka & tanda baca (sisakan huruf saja)
    4. Tokenisasi
    5. Hapus stopword (Inggris + Indonesia)
    6. Hapus token terlalu pendek (<3 huruf)
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # hapus URL
    text = re.sub(r"[^a-zA-Z\s]", " ", text)              # hapus angka & simbol
    text = re.sub(r"\s+", " ", text).strip()              # rapikan spasi

    tokens = word_tokenize(text)

    stop_words = set(stopwords.words("english")) | INDONESIAN_STOPWORDS
    tokens = [t for t in tokens if t not in stop_words and len(t) >= 3]

    return tokens


# ---------------------------------------------------------------------------
# 3. TF-IDF
# ---------------------------------------------------------------------------
def run_tfidf(preprocessed_docs: dict) -> pd.DataFrame:

    filenames = list(preprocessed_docs.keys())
    joined_texts = [" ".join(tokens) for tokens in preprocessed_docs.values()]

    vectorizer = TfidfVectorizer(max_features=2000)
    tfidf_matrix = vectorizer.fit_transform(joined_texts)
    feature_names = vectorizer.get_feature_names_out()

    rows = []
    for i, filename in enumerate(filenames):
        scores = tfidf_matrix[i].toarray().flatten()
        top_indices = scores.argsort()[::-1][:TOP_N_KEYWORDS]
        for rank, idx in enumerate(top_indices, start=1):
            rows.append({
                "paper": filename,
                "rank": rank,
                "keyword": feature_names[idx],
                "tfidf_score": round(float(scores[idx]), 4),
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. WORD EMBEDDING (Word2Vec)
# ---------------------------------------------------------------------------
def run_word_embedding(preprocessed_docs: dict, sample_words: list) -> dict:

    sentences = list(preprocessed_docs.values())  # tiap paper = 1 "kalimat" token panjang

    model = Word2Vec(
        sentences=sentences,
        vector_size=100,
        window=5,
        min_count=2,     # kata harus muncul minimal 2x di korpus
        workers=4,
        epochs=50,       # korpus kecil, perlu epoch lebih banyak supaya belajar cukup
    )

    results = {}
    for word in sample_words:
        if word in model.wv:
            similar = model.wv.most_similar(word, topn=5)
            results[word] = [{"word": w, "similarity": round(float(s), 4)} for w, s in similar]
        else:
            results[word] = "Kata tidak ditemukan di korpus (mungkin muncul <2 kali atau beda bentuk kata)."

    return results, model


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ensure_nltk_data()

    # 1. Dataset
    raw_dataset = load_dataset(PAPERS_DIR)
    if not raw_dataset:
        print("[STOP] Tidak ada paper untuk diproses. Pastikan folder papers/ di root project terisi.")
        return

    # 2. Preprocessing
    print("[PREPROCESSING] Membersihkan & tokenisasi semua paper...")
    preprocessed_docs = {}
    preprocessing_examples = []
    for filename, text in raw_dataset.items():
        tokens = preprocess_text(text)
        preprocessed_docs[filename] = tokens
        preprocessing_examples.append({
            "paper": filename,
            "before_preview": text[:300].replace("\n", " "),
            "after_preview": " ".join(tokens[:50]),
            "total_tokens_after_cleaning": len(tokens),
        })

    pd.DataFrame(preprocessing_examples).to_csv(
        os.path.join(OUTPUT_DIR, "1_preprocessing_before_after.csv"), index=False
    )
    print(f"[PREPROCESSING] Selesai. Contoh before/after disimpan di {OUTPUT_DIR}/1_preprocessing_before_after.csv\n")

    # 3. TF-IDF
    print("[TF-IDF] Menghitung skor TF-IDF per paper...")
    tfidf_df = run_tfidf(preprocessed_docs)
    tfidf_df.to_csv(os.path.join(OUTPUT_DIR, "2_tfidf_top_keywords.csv"), index=False)
    print(f"[TF-IDF] Selesai. Top {TOP_N_KEYWORDS} keyword per paper disimpan di {OUTPUT_DIR}/2_tfidf_top_keywords.csv\n")

    # Tampilkan ringkas ke terminal juga
    for filename in preprocessed_docs:
        top5 = tfidf_df[tfidf_df["paper"] == filename].head(5)["keyword"].tolist()
        print(f"   {filename}: {', '.join(top5)}")
    print()

    # 4. Word Embedding
    print("[WORD EMBEDDING] Melatih model Word2Vec dari korpus paper...")
    sample_words = ["bert", "sentiment", "model", "embedding", "indobert", "analysis"]
    embedding_results, w2v_model = run_word_embedding(preprocessed_docs, sample_words)

    with open(os.path.join(OUTPUT_DIR, "3_word_embedding_results.json"), "w", encoding="utf-8") as f:
        json.dump(embedding_results, f, ensure_ascii=False, indent=2)

    w2v_model.save(os.path.join(OUTPUT_DIR, "word2vec_model.bin"))

    print(f"[WORD EMBEDDING] Selesai. Hasil disimpan di {OUTPUT_DIR}/3_word_embedding_results.json\n")
    print("   Contoh kata paling mirip (berdasarkan korpus paper kamu):")
    for word, result in embedding_results.items():
        if isinstance(result, list):
            mirip = ", ".join(f"{r['word']}({r['similarity']})" for r in result)
            print(f"   - '{word}' mirip dengan: {mirip}")
        else:
            print(f"   - '{word}': {result}")

    print(f"\n[SELESAI] Semua hasil tersimpan di folder '{OUTPUT_DIR}/'. Siap di-screenshot untuk Padlet.")


if __name__ == "__main__":
    main()