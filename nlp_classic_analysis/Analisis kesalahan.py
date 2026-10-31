import os
import csv
import statistics
import collections

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output_uts")
PATH_SARAN = os.path.join(OUTPUT_DIR, "pasangan_saran_label.csv")
PATH_KUNCI = os.path.join(OUTPUT_DIR, "pasangan_kunci.csv")
AMBANG_ANALISIS = 0.85
AMBANG_SENSITIVITAS = (0.85, 0.90, 0.95)

baris_laporan = []


def cetak(teks=""):
    print(teks)
    baris_laporan.append(teks)


def muat():
    kunci = {r["id"].strip(): r for r in csv.DictReader(open(PATH_KUNCI, encoding="utf-8-sig"))}
    data = []
    for r in csv.DictReader(open(PATH_SARAN, encoding="utf-8-sig")):
        k = kunci[r["id"].strip()]
        data.append({
            "id": int(r["id"]), "a": r["istilah_a"], "b": r["istilah_b"],
            "label": int(r["label_saran"]), "kategori": r["kategori_alasan"],
            "sim": float(k["similarity"]), "asal": k["asal_pasangan"],
        })
    return data


def metrik(data, label_fn, ambang):
    tp = sum(1 for d in data if d["sim"] >= ambang and label_fn(d) == 1)
    fp = sum(1 for d in data if d["sim"] >= ambang and label_fn(d) == 0)
    fn = sum(1 for d in data if d["sim"] < ambang and label_fn(d) == 1)
    tn = sum(1 for d in data if d["sim"] < ambang and label_fn(d) == 0)
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * p * r / (p + r) if (tp + fp) and (tp + fn) and (p + r) else 0.0
    return tp, fp, fn, tn, p, r, f1


def kelompok(kategori):
    return kategori.split(" (")[0].split(" ->")[0]


def main():
    data = muat()
    cetak(f"Pasangan: {len(data)} | label 1: {sum(d['label'] for d in data)}")

    fp = sorted([d for d in data if d["sim"] >= AMBANG_ANALISIS and d["label"] == 0], key=lambda d: -d["sim"])
    fn = sorted([d for d in data if d["sim"] < AMBANG_ANALISIS and d["label"] == 1], key=lambda d: d["sim"])

    cetak(f"\n=== SALAH GABUNG (FP) pada ambang {AMBANG_ANALISIS}: {len(fp)} pasangan ===")
    for d in fp:
        cetak(f"{d['id']:>4} {d['sim']:.3f} | {d['a']}  <->  {d['b']}  [{kelompok(d['kategori'])}]")
    cetak("Per kelompok: " + str(dict(collections.Counter(kelompok(d["kategori"]) for d in fp))))

    cetak(f"\n=== TERLEWAT (FN) pada ambang {AMBANG_ANALISIS}: {len(fn)} pasangan ===")
    for d in fn:
        cetak(f"{d['id']:>4} {d['sim']:.3f} | {d['a']}  <->  {d['b']}  [{d['kategori']}]")
    cetak("Per jenis: " + str(dict(collections.Counter(d["kategori"] for d in fn))))

    cetak("\n=== KEMIRIPAN PER JENIS PASANGAN ===")
    cetak(f"{'kelompok':<46} {'n':>3} {'rata2':>6} {'min':>6} {'maks':>6}  >= {AMBANG_ANALISIS}")
    grup = collections.defaultdict(list)
    for d in data:
        if d["label"] == 1:
            grup["DUPLIKAT: " + d["kategori"]].append(d["sim"])
        elif d["asal"] == "kemiripan_tinggi":
            grup["BUKAN DUPLIKAT (80 teratas): " + kelompok(d["kategori"])].append(d["sim"])
    for nama, v in grup.items():
        cetak(f"{nama[:46]:<46} {len(v):>3} {statistics.mean(v):>6.3f} {min(v):>6.3f} {max(v):>6.3f}  "
              f"{sum(x >= AMBANG_ANALISIS for x in v)}/{len(v)}")

    cetak("\n=== SENSITIVITAS: bagaimana jika pasangan RAGU dianggap duplikat ===")
    skenario = (
        ("label akhir (ragu = 0)", lambda d: d["label"]),
        ("ragu dianggap duplikat (1)", lambda d: 1 if d["label"] == 1 or d["kategori"].startswith("RAGU") else 0),
    )
    for nama, fn_label in skenario:
        cetak(f"{nama} | positif: {sum(fn_label(d) for d in data)}")
        for a in AMBANG_SENSITIVITAS:
            tp, fp_, fn_, tn, p, r, f1 = metrik(data, fn_label, a)
            cetak(f"   {a:.2f}: TP {tp} FP {fp_} FN {fn_} TN {tn} | precision {p:.3f} recall {r:.3f} F1 {f1:.3f}")

    path_txt = os.path.join(OUTPUT_DIR, "analisis_kesalahan.txt")
    with open(path_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(baris_laporan))
    print(f"\n[SELESAI] Salinan hasil tersimpan di {path_txt}")


if __name__ == "__main__":
    main()