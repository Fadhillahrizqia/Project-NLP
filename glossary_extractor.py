

import os
import json
import re
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from load_documents import load_and_chunk

load_dotenv()

GEMINI_MODEL = "gemini-3.5-flash-lite"  # model terbaru per generasi Gemini 3.x, lebih hemat kuota
OUTPUT_JSON = "glossary.json"
OUTPUT_MD = "glossary.md"
BASE_DELAY = 1.5   # jeda dasar antar-request (detik), sopan ke API meski belum tentu kena limit
MAX_RETRIES = 5    # percobaan ulang maksimal kalau kena rate limit (429)

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EXTRACTION_SYSTEM_PROMPT = """\
Kamu adalah asisten riset yang bertugas mengekstrak istilah teknis dari potongan teks jurnal ilmiah.

ATURAN PENTING:
- Hanya ambil istilah teknis/jargon khas bidang ilmu (misal: nama metode, konsep teknis, algoritma, teori).
- JANGAN ambil kata/frasa umum seperti "penelitian ini", "hasil penelitian", "data yang digunakan", "metode penelitian" (terlalu generik).
- JANGAN ambil istilah yang hanya disebut SEKILAS sebagai contoh penerapan di bidang lain yang TIDAK berkaitan dengan topik utama teks (misalnya di bagian tinjauan pustaka/related work yang menyebut penerapan deep learning di bidang lain seperti deteksi kanker, prediksi harga minyak, konstruksi terowongan, dll). Fokus HANYA pada istilah yang benar-benar dibahas atau relevan dengan topik inti teks ini.
- Untuk setiap istilah, buat definisi singkat (1-2 kalimat) HANYA berdasarkan konteks teks yang diberikan, jangan mengarang dari pengetahuan umum di luar teks.
- WAJIB tulis definisi dalam Bahasa Indonesia yang baik dan baku, APAPUN bahasa asli teks sumbernya (Inggris maupun Indonesia). Jangan campur bahasa Inggris di dalam definisi kecuali istilah teknis itu sendiri memang tidak ada padanan katanya.
- Jika dalam teks tidak ada istilah teknis yang layak, kembalikan array kosong.

Kembalikan HASIL HANYA dalam format JSON array dengan struktur berikut:
[
  {"term": "nama istilah", "definition": "definisi singkat berdasarkan konteks, dalam Bahasa Indonesia"}
]
"""


def extract_terms_from_chunk(chunk_text: str, source_file: str) -> list:

    delay = BASE_DELAY

    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=f"Teks:\n{chunk_text}",
                config=types.GenerateContentConfig(
                    system_instruction=EXTRACTION_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            raw_text = response.text.strip()
            terms = json.loads(raw_text)
            for t in terms:
                t["source_file"] = source_file
            return terms

        except json.JSONDecodeError:
            print(f"[WARNING] Gagal parse JSON untuk chunk dari {source_file}, dilewati.")
            return []

        except Exception as e:
            err_str = str(e)
            is_rate_limit = any(code in err_str for code in ["429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"])

            if is_rate_limit and attempt < MAX_RETRIES - 1:
                print(f"[RATE LIMIT] Kena limit Gemini, tunggu {delay:.0f}s lalu coba lagi "
                      f"(percobaan {attempt + 1}/{MAX_RETRIES})...")
                time.sleep(delay)
                delay = min(delay * 2, 60)  # naik bertahap, maksimal 60 detik
                continue
            else:
                print(f"[ERROR] {e}")
                return []

    print(f"[WARNING] Gagal ekstrak chunk dari {source_file} setelah {MAX_RETRIES} percobaan, dilewati.")
    return []


def normalize_term(term: str) -> str:
    """Normalisasi istilah supaya variasi kapitalisasi/spasi dianggap sama saat deduplikasi."""
    return term.strip().lower()


def is_reference_chunk(text: str) -> bool:

    bracket_citations = len(re.findall(r"\[\d{1,3}\]", text))
    year_parens = len(re.findall(r"\(\d{4}\)", text))
    has_reference_heading = bool(re.search(r"\b(REFERENCES?|DAFTAR PUSTAKA|BIBLIOGRAPHY)\b", text, re.IGNORECASE))
    et_al_count = len(re.findall(r"\bet al\.?\b", text, re.IGNORECASE))

    # Penanda khas format sitasi jurnal IEEE-style, yang menulis tahun tanpa kurung
    doi_count = len(re.findall(r"\bdoi\s*:", text, re.IGNORECASE))
    pp_count = len(re.findall(r"\bpp\.\s*\d", text))
    vol_count = len(re.findall(r"\bvol\.\s*\d", text, re.IGNORECASE))
    ieee_style_signal = doi_count >= 1 or pp_count >= 2 or vol_count >= 2

    if has_reference_heading:
        return True
    if bracket_citations >= 3 and (year_parens >= 2 or et_al_count >= 2 or ieee_style_signal):
        return True
    return False


def build_glossary():
    chunks = load_and_chunk()
    if not chunks:
        return

    glossary_map = {}
    total = len(chunks)
    skipped_reference_chunks = 0

    for i, chunk in enumerate(chunks):
        source_file = chunk.metadata.get("source_file", "unknown")

        if is_reference_chunk(chunk.page_content):
            print(f"[SKIP] Chunk {i + 1}/{total} terdeteksi sebagai daftar pustaka/referensi, dilewati.")
            skipped_reference_chunks += 1
            continue

        print(f"[EXTRACT] Memproses chunk {i + 1}/{total} dengan Gemini...")
        terms = extract_terms_from_chunk(chunk.page_content, source_file)

        for t in terms:
            key = normalize_term(t["term"])
            if not key:
                continue
            if key not in glossary_map:
                glossary_map[key] = {
                    "term_display": t["term"].strip(),
                    "definitions": [],
                    "sources": set(),
                }
            glossary_map[key]["definitions"].append(t["definition"])
            glossary_map[key]["sources"].add(t["source_file"])

        # Jeda dasar sopan antar-request (bukan penjaga utama - backoff di atas yang utama)
        time.sleep(BASE_DELAY)

    final_glossary = []
    for key, data in glossary_map.items():
        final_glossary.append({
            "term": data["term_display"],
            "definition": data["definitions"][0],
            "jumlah_kemunculan": len(data["definitions"]),
            "sumber_file": sorted(list(data["sources"])),
        })

    final_glossary.sort(key=lambda x: x["term"].lower())

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(final_glossary, f, ensure_ascii=False, indent=2)

    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write("# Glosarium Istilah\n\n")
        f.write("| Istilah | Definisi | Muncul di | Jumlah Kemunculan |\n")
        f.write("|---|---|---|---|\n")
        for item in final_glossary:
            sumber = ", ".join(item["sumber_file"])
            definisi = item["definition"].replace("\n", " ")
            f.write(f"| {item['term']} | {definisi} | {sumber} | {item['jumlah_kemunculan']} |\n")

    print(f"\n[SUKSES] Glosarium berisi {len(final_glossary)} istilah unik.")
    print(f"[INFO] {skipped_reference_chunks} chunk daftar pustaka dilewati (hemat kuota API).")
    print(f"[SUKSES] Tersimpan di '{OUTPUT_JSON}' dan '{OUTPUT_MD}'.")


if __name__ == "__main__":
    build_glossary()