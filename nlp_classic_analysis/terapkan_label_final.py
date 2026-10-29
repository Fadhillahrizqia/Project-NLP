import os
import csv
import shutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output_uts")
PATH_SARAN = os.path.join(OUTPUT_DIR, "pasangan_saran_label.csv")
PATH_NILAI = os.path.join(OUTPUT_DIR, "pasangan_untuk_dinilai.csv")
PATH_CADANGAN = os.path.join(OUTPUT_DIR, "pasangan_untuk_dinilai_label_awal.csv")


def main():
    for p in (PATH_SARAN, PATH_NILAI):
        if not os.path.exists(p):
            raise SystemExit(f"File tidak ditemukan: {p}")

    saran = list(csv.DictReader(open(PATH_SARAN, encoding="utf-8-sig")))
    lama = list(csv.DictReader(open(PATH_NILAI, encoding="utf-8-sig")))

    label_final = {}
    for r in saran:
        nilai = (r.get("label_saran") or "").strip()
        if nilai not in ("0", "1"):
            raise SystemExit(f"Baris id {r['id']}: label_saran harus 0 atau 1, ditemukan '{nilai}'")
        label_final[r["id"].strip()] = nilai

    id_lama = {r["id"].strip() for r in lama}
    if id_lama != set(label_final):
        raise SystemExit("Kumpulan id di kedua file tidak sama. Pastikan keduanya berasal dari run yang sama.")

    if not os.path.exists(PATH_CADANGAN):
        shutil.copyfile(PATH_NILAI, PATH_CADANGAN)
        print("Label lama dicadangkan ke:", PATH_CADANGAN)
    else:
        print("Cadangan label awal sudah ada, tidak ditimpa:", PATH_CADANGAN)

    with open(PATH_NILAI, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "istilah_a", "istilah_b", "label"])
        for r in lama:
            w.writerow([r["id"], r["istilah_a"], r["istilah_b"], label_final[r["id"].strip()]])

    n1 = sum(1 for v in label_final.values() if v == "1")
    print(f"Selesai. Label baru: {n1} berlabel 1, {len(label_final) - n1} berlabel 0.")
    print("Sekarang jalankan: python evaluasi_pasangan.py")


if __name__ == "__main__":
    main()