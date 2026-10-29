import os
import csv

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output_uts")
PATH_NILAI = os.path.join(OUTPUT_DIR, "pasangan_untuk_dinilai.csv")
PATH_KUNCI = os.path.join(OUTPUT_DIR, "pasangan_kunci.csv")

AMBANG = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


def baca_data():
    nilai = {r["id"]: r for r in csv.DictReader(open(PATH_NILAI, encoding="utf-8-sig"))}
    kunci = {r["id"]: r for r in csv.DictReader(open(PATH_KUNCI, encoding="utf-8-sig"))}
    data, dibuang = [], 0
    for i, r in nilai.items():
        label = (r.get("label") or "").strip()
        if label not in ("0", "1") or i not in kunci:
            dibuang += 1
            continue
        data.append({
            "id": int(i), "a": r["istilah_a"], "b": r["istilah_b"],
            "label": int(label), "sim": float(kunci[i]["similarity"]),
            "asal": kunci[i]["asal_pasangan"],
        })
    return data, dibuang


def hitung(data, ambang):
    tp = sum(1 for d in data if d["sim"] >= ambang and d["label"] == 1)
    fp = sum(1 for d in data if d["sim"] >= ambang and d["label"] == 0)
    fn = sum(1 for d in data if d["sim"] < ambang and d["label"] == 1)
    tn = sum(1 for d in data if d["sim"] < ambang and d["label"] == 0)
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if (tp + fp) and (tp + fn) and (precision + recall) else 0.0)
    return {"ambang": ambang, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": precision, "recall": recall, "F1": f1}


def main():
    data, dibuang = baca_data()
    n_pos = sum(d["label"] for d in data)
    print(f"Pasangan dipakai: {len(data)} (dibuang karena label kosong/tidak valid: {dibuang})")
    print(f"Label 1 (duplikat): {n_pos} | Label 0: {len(data) - n_pos}")
    for asal in sorted({d["asal"] for d in data}):
        sub = [d for d in data if d["asal"] == asal]
        print(f"  asal '{asal}': {len(sub)} pasangan, {sum(d['label'] for d in sub)} berlabel 1")

    hasil = [hitung(data, a) for a in AMBANG]
    print("\nAmbang | TP  FP  FN  TN | precision  recall   F1")
    for h in hasil:
        p = "  n/a  " if h["precision"] != h["precision"] else f"{h['precision']:.3f}"
        r = "  n/a  " if h["recall"] != h["recall"] else f"{h['recall']:.3f}"
        print(f" {h['ambang']:.2f}  | {h['TP']:>3} {h['FP']:>3} {h['FN']:>3} {h['TN']:>3} |  {p:>6}   {r:>6}  {h['F1']:.3f}")

    with open(os.path.join(OUTPUT_DIR, "evaluasi_ambang.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["ambang", "TP", "FP", "FN", "TN", "precision", "recall", "F1"])
        for h in hasil:
            w.writerow([h["ambang"], h["TP"], h["FP"], h["FN"], h["TN"],
                        "" if h["precision"] != h["precision"] else round(h["precision"], 4),
                        "" if h["recall"] != h["recall"] else round(h["recall"], 4),
                        round(h["F1"], 4)])

    terbaik = max(hasil, key=lambda h: (h["F1"], h["ambang"]))
    a = terbaik["ambang"]
    print(f"\nAmbang dengan F1 tertinggi pada sampel ini: {a:.2f} (F1 = {terbaik['F1']:.3f})")
    salah = []
    for d in data:
        prediksi = 1 if d["sim"] >= a else 0
        if prediksi != d["label"]:
            salah.append({**d, "jenis": "salah gabung (FP)" if prediksi == 1 else "terlewat (FN)"})
    salah.sort(key=lambda d: (d["jenis"], -d["sim"]))
    with open(os.path.join(OUTPUT_DIR, "evaluasi_kesalahan.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["jenis", "id", "istilah_a", "istilah_b", "similarity", "label_kamu"])
        for d in salah:
            w.writerow([d["jenis"], d["id"], d["a"], d["b"], d["sim"], d["label"]])
    print(f"Kesalahan pada ambang tersebut: {len(salah)} pasangan -> evaluasi_kesalahan.csv")

    print("\nCATATAN KETERBATASAN: pasangan yang dinilai hanya sampel (kemiripan tertinggi + acak)")
    print("dari seluruh pasangan istilah, jadi recall hanya berlaku untuk sampel ini, bukan seluruh glosarium.")
    print("Ambang 'terbaik' dipilih dari data yang sama dengan yang dinilai, jadi bisa terlalu optimis.")


if __name__ == "__main__":
    main()