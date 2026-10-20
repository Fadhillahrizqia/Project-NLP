# Agent Ekstraksi Glosarium Otomatis (NLP Agent — Bidang Penelitian)

Versi ini menggunakan **Google Gemini API (Free Tier)** sebagai "otak" agent.
Alur kerja & struktur project **identik** dengan versi Claude — yang berbeda
hanya cara memanggil API di dalam `glossary_extractor.py`.

## Struktur Project
```
glossary_agent_gemini/
├── requirements.txt      # daftar library yang dibutuhkan
├── load_documents.py     # Tahap 1: baca & pecah PDF jadi chunk (TIDAK BERUBAH dari versi Claude)
├── glossary_extractor.py # Tahap 2-5: ekstraksi istilah + definisi + susun glosarium (via Gemini)
├── app.py                # Tahap 6: antarmuka demo (Streamlit)
├── papers/                # taruh PDF jurnal kamu di sini
├── glossary.json          # otomatis terbuat, hasil glosarium (format data)
└── glossary.md            # otomatis terbuat, hasil glosarium (format baca/lampiran laporan)
```

## Cara Menjalankan

1. **Install dependency**
   ```bash
   pip install -r requirements.txt
   ```

2. **Siapkan API Key Gemini**
   Buat API key gratis di https://aistudio.google.com/apikey (login pakai akun Google,
   tidak perlu kartu kredit). Buat file `.env` di folder ini, isi:
   ```
   GEMINI_API_KEY=isi_dengan_api_key_kamu
   ```

3. **Taruh PDF jurnal** di folder `papers/` (5-10 paper, satu bidang riset yang sama).

4. **Jalankan ekstraksi**
   ```bash
   python glossary_extractor.py
   ```
   atau lewat UI: `streamlit run app.py`

## Catatan Penting: Rate Limit Gemini Free Tier

Google **tidak lagi mempublikasikan angka RPM/RPD tetap** untuk free tier —
limit sekarang bersifat *project-specific* dan bisa berbeda tiap akun, serta
bisa berubah sewaktu-waktu. Karena itu, `glossary_extractor.py` sudah
dilengkapi **retry otomatis dengan exponential backoff**: kalau kena error
429 (rate limit), sistem otomatis menunggu (2s → 4s → 8s → ... maks 60s)
lalu mencoba lagi, sampai 5 kali percobaan per chunk.

Kalau proses sering banget tertahan karena rate limit:
- Cek limit aktual akun kamu di **Google AI Studio → Settings → Usage**
- Coba ganti model di `glossary_extractor.py` dari `gemini-2.5-flash` ke
  `gemini-2.5-flash-lite` (biasanya kuota lebih longgar)
- Kurangi jumlah PDF yang diproses sekaligus (proses bertahap 2-3 PDF per sesi)

## Mapping ke Laporan UAS

| Bagian Laporan | Isi dari Project Ini |
|---|---|
| Bab I - Latar Belakang | Masalah: peneliti/mahasiswa pemula kesulitan memahami istilah teknis saat baru masuk ke suatu topik riset |
| Bab II - Tinjauan Pustaka | Konsep AI Agent, NLP, Term Extraction, Large Language Model (LLM) |
| Bab III - Metodologi | Diagram arsitektur (ingest → term extraction → deduplication → definition generation → compilation), termasuk penanganan rate limit via retry/backoff |
| Bab IV - Implementasi & Hasil | Screenshot `app.py`, contoh glosarium hasil (`glossary.md`), hasil evaluasi akurasi definisi |
| Bab V - Kesimpulan | Ringkasan manfaat, keterbatasan (misal: definisi hanya diambil dari kemunculan pertama, rate limit free tier bisa memperlambat proses), dan saran pengembangan |
