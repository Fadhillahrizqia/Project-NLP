"""
representation_ml_dl.py

Lanjutan dari preprocessing_tfidf_embedding.py, untuk memenuhi instruksi
tambahan dosen:
    3. Representasi Terstruktur TF-IDF + 1 Algoritma Machine Learning
    4. Representasi Word Embedding + 1 Algoritma Deep Learning

Pendekatan yang dipakai:
- TF-IDF + K-Means Clustering (ML klasik, unsupervised): mengelompokkan
  paper berdasarkan vektor TF-IDF-nya, tanpa label manual.
- Word Embedding (Word2Vec) + Neural Network / MLPClassifier (representasi
  deep learning paling dasar, multi-layer perceptron): dilatih memprediksi
  label cluster hasil K-Means, berdasarkan rata-rata vektor embedding tiap
  paper. Ini menunjukkan representasi dense (embedding) juga bisa memisahkan
  dokumen topik berbeda, selaras dengan hasil representasi sparse (TF-IDF).

PENTING - keterbatasan yang harus disebutkan jujur di laporan: dataset cuma
5 paper, jadi ini DEMONSTRASI KONSEP, bukan model yang divalidasi secara
statistik (train/test split pada 5 data tidak bermakna secara ilmiah, jadi
akurasi yang dilaporkan adalah akurasi pada data latih itu sendiri).

Cara pakai:
    python representation_ml_dl.py
(WAJIB jalankan preprocessing_tfidf_embedding.py dulu minimal sekali sebelumnya,
karena script ini memakai word2vec_model.bin yang dihasilkan dari situ)
"""

import os
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPClassifier
from gensim.models import Word2Vec

from preprocessing_tfidf_embedding import (
    load_dataset, preprocess_text, PAPERS_DIR, OUTPUT_DIR
)

WORD2VEC_PATH = os.path.join(OUTPUT_DIR, "word2vec_model.bin")
N_CLUSTERS = 2  # asumsi: 1 cluster topik utama (sentiment/BERT) + 1 cluster "lainnya"


def get_document_vector(tokens: list, w2v_model) -> np.ndarray:
    """Rata-rata vektor Word2Vec dari semua token suatu dokumen -> 1 vektor per dokumen."""
    vectors = [w2v_model.wv[t] for t in tokens if t in w2v_model.wv]
    if not vectors:
        return np.zeros(w2v_model.vector_size)
    return np.mean(vectors, axis=0)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- Load & preprocess ulang (pakai fungsi yang sama dari script sebelumnya) ---
    raw_dataset = load_dataset(PAPERS_DIR)
    if not raw_dataset:
        print("[STOP] Tidak ada paper ditemukan di folder papers/.")
        return

    preprocessed = {fname: preprocess_text(text) for fname, text in raw_dataset.items()}
    filenames = list(preprocessed.keys())

    # =========================================================================
    # 3. REPRESENTASI TERSTRUKTUR: TF-IDF + ALGORITMA ML (K-MEANS CLUSTERING)
    # =========================================================================
    print("\n=== 3. TF-IDF + K-Means Clustering (Machine Learning) ===")
    joined_texts = [" ".join(tokens) for tokens in preprocessed.values()]
    vectorizer = TfidfVectorizer(max_features=2000)
    tfidf_matrix = vectorizer.fit_transform(joined_texts)

    n_clusters = min(N_CLUSTERS, len(filenames))  # jaga-jaga kalau paper < 2
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(tfidf_matrix)

    cluster_results = []
    for fname, label in zip(filenames, cluster_labels):
        cluster_results.append({"paper": fname, "cluster_tfidf_kmeans": int(label)})
        print(f"   {fname} -> Cluster {label}")

    # =========================================================================
    # 4. REPRESENTASI WORD EMBEDDING + ALGORITMA DEEP LEARNING (NEURAL NETWORK)
    # =========================================================================
    print("\n=== 4. Word Embedding + Neural Network / MLPClassifier (Deep Learning) ===")
    if not os.path.exists(WORD2VEC_PATH):
        print(f"[ERROR] Model Word2Vec belum ada di {WORD2VEC_PATH}.")
        print("        Jalankan dulu: python preprocessing_tfidf_embedding.py")
        return

    w2v_model = Word2Vec.load(WORD2VEC_PATH)
    doc_vectors = np.array([get_document_vector(preprocessed[f], w2v_model) for f in filenames])

    # Label target = cluster hasil K-Means di atas (dipakai sebagai "pseudo-label"
    # supaya neural network punya target untuk dipelajari dan diprediksi)
    y = cluster_labels

    # Neural network sangat sederhana (1 hidden layer kecil), karena datanya cuma
    # beberapa dokumen - ini demonstrasi konsep, bukan model produksi
    mlp = MLPClassifier(hidden_layer_sizes=(8,), max_iter=2000, random_state=42)
    mlp.fit(doc_vectors, y)
    predictions = mlp.predict(doc_vectors)

    nn_results = []
    for fname, true_label, pred_label in zip(filenames, y, predictions):
        nn_results.append({
            "paper": fname,
            "cluster_label_asli": int(true_label),
            "prediksi_neural_network": int(pred_label),
            "cocok": bool(true_label == pred_label),
        })
        status = "COCOK" if true_label == pred_label else "BEDA"
        print(f"   {fname}: label asli={true_label}, prediksi NN={pred_label} ({status})")

    training_accuracy = mlp.score(doc_vectors, y)
    print(f"\n   Akurasi neural network pada data (training): {training_accuracy * 100:.1f}%")
    print("   CATATAN JUJUR: ini akurasi pada data yang SAMA dipakai untuk melatih,")
    print("   karena dataset cuma beberapa dokumen - tidak cukup untuk train/test")
    print("   split yang valid secara statistik. Ini demonstrasi konsep penerapan")
    print("   neural network pada representasi embedding, bukan model tervalidasi.")

    # --- Simpan hasil ---
    pd.DataFrame(cluster_results).to_csv(
        os.path.join(OUTPUT_DIR, "4_tfidf_kmeans_clustering.csv"), index=False
    )
    pd.DataFrame(nn_results).to_csv(
        os.path.join(OUTPUT_DIR, "5_embedding_neuralnetwork_classification.csv"), index=False
    )
    print(f"\n[SELESAI] Hasil tersimpan di:")
    print(f"   - {OUTPUT_DIR}/4_tfidf_kmeans_clustering.csv")
    print(f"   - {OUTPUT_DIR}/5_embedding_neuralnetwork_classification.csv")


if __name__ == "__main__":
    main()
