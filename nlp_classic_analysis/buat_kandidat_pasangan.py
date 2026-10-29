import os
import csv
import json
import random
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GLOSSARY_PATH = os.path.join(SCRIPT_DIR, "..", "glossary.json")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output_uts")

MODEL_NAME = "sentence-transformers/LaBSE"
N_TINGGI = 80   # jumlah pasangan dengan kemiripan tertinggi
N_ACAK = 40     # jumlah pasangan acak dari sisanya
SEED = 42


def pilih_pasangan(sim, n_tinggi, n_acak, seed=42):
    """Pilih pasangan (i, j) dari matriks kemiripan: n_tinggi teratas + n_acak acak dari sisanya."""
    n = sim.shape[0]
    iu, ju = np.triu_indices(n, k=1)          # tiap pasangan hanya sekali, tanpa diri sendiri
    nilai = sim[iu, ju]
    urutan = np.argsort(-nilai)
    tinggi = urutan[:n_tinggi]
    sisa = urutan[n_tinggi:]
    rng = np.random.default_rng(seed)
    acak = rng.choice(sisa, size=min(n_acak, len(sisa)), replace=False)

    hasil = [(int(iu[k]), int(ju[k]), float(nilai[k]), "kemiripan_tinggi") for k in tinggi]
    hasil += [(int(iu[k]), int(ju[k]), float(nilai[k]), "acak") for k in acak]
    return hasil


def main():
    from sentence_transformers import SentenceTransformer, util

    with open(GLOSSARY_PATH, encoding="utf-8") as f:
        glosarium = json.load(f)
    terms = [g["term"] for g in glosarium]
    print(f"Jumlah istilah di glosarium: {len(terms)}")

    print(f"Memuat model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    emb = model.encode(terms, show_progress_bar=True)
    sim = util.cos_sim(emb, emb).cpu().numpy()

    pasangan = pilih_pasangan(sim, N_TINGGI, N_ACAK, SEED)
    random.Random(SEED).shuffle(pasangan)     # acak urutan supaya penilaian tidak bias oleh urutan

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path_nilai = os.path.join(OUTPUT_DIR, "pasangan_untuk_dinilai.csv")
    path_kunci = os.path.join(OUTPUT_DIR, "pasangan_kunci.csv")

    with open(path_nilai, "w", newline="", encoding="utf-8-sig") as f_nilai, \
         open(path_kunci, "w", newline="", encoding="utf-8-sig") as f_kunci:
        w_nilai, w_kunci = csv.writer(f_nilai), csv.writer(f_kunci)
        w_nilai.writerow(["id", "istilah_a", "istilah_b", "label"])
        w_kunci.writerow(["id", "similarity", "asal_pasangan"])
        for nomor, (a, b, s, asal) in enumerate(pasangan, start=1):
            w_nilai.writerow([nomor, terms[a], terms[b], ""])
            w_kunci.writerow([nomor, round(s, 4), asal])

    print(f"\n[SELESAI] {len(pasangan)} pasangan siap dinilai.")
    print(f"Isi kolom 'label' di: {path_nilai}")
    print("  1 = dua istilah menunjuk konsep yang sama (aman digabung)")
    print("  0 = bukan duplikat")


if __name__ == "__main__":
    main()