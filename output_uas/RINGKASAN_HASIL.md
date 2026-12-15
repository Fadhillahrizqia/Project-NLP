# Ringkasan Hasil Agent Glosarium
Dibuat: 2026-12-15 15:38 | model: gemini-3.5-flash-lite | langkah agent: 15

## Angka utama
- Istilah awal: 444 (akhir ditambah jumlah penggabungan) | istilah akhir: 419
- Digabung otomatis (bentuk sama): 15
- Ditolak agent (konsep berbeda): 42
- Masuk antrean tinjau manusia: 15 (sudah ditinjau 15, digabung manusia 10)
- Sumber paper di hasil: Topik 2.pdf, Topik 3.pdf, Topik 4.pdf, Topik 5.pdf, referensi 9.pdf
- Alat yang dipanggil agent: queue_for_review x5, get_status x3, load_existing_glossary x1, find_duplicate_candidates x1, auto_merge_safe_pairs x1, list_candidates x1, dismiss_pairs x1, save_results x1

## Contoh penggabungan otomatis
- Naïve Bayes -> Naive Bayes (skor 0.958)
- SemEval-2017 -> SemEval 2017 (skor 0.9523)
- Sentiment Lexicon-based Labeling -> sentiment lexicon -based labeling (skor 0.9488)
- RGB-D camera -> RGB-D cameras (skor 0.9419)
- ultrasonic sensor -> ultrasonic sensors (skor 0.9408)
- BERT models -> BERT Model (skor 0.927)
- Epoch -> Epochs (skor 0.924)
- F1 Scores -> F1-score (skor 0.9208)
- token -> tokens (skor 0.9147)
- Convolutional Neural Network -> convolutional neural networks (skor 0.9107)

## Contoh penolakan oleh agent
- [CLS] token | token (skor 0.9862): Pasangan memiliki konsep, model, komponen, metrik, atau cakupan spesifik yang berbeda (bukan sekadar variasi penulisan atau singkatan).
- noise reduction autoencoder | Noised reduction autoencoder (skor 0.9422): Pasangan memiliki konsep, model, komponen, metrik, atau cakupan spesifik yang berbeda (bukan sekadar variasi penulisan atau singkatan).
- ultrasonic detectors | ultrasonic sensors (skor 0.9396): Pasangan memiliki konsep, model, komponen, metrik, atau cakupan spesifik yang berbeda (bukan sekadar variasi penulisan atau singkatan).
- smartphone technologies | smartphone-based technologies (skor 0.9385): Pasangan memiliki konsep, model, komponen, metrik, atau cakupan spesifik yang berbeda (bukan sekadar variasi penulisan atau singkatan).
- Accuracy | Precision (skor 0.9109): Pasangan memiliki konsep, model, komponen, metrik, atau cakupan spesifik yang berbeda (bukan sekadar variasi penulisan atau singkatan).
- [CLS] token | tokens (skor 0.9039): Pasangan memiliki konsep, model, komponen, metrik, atau cakupan spesifik yang berbeda (bukan sekadar variasi penulisan atau singkatan).
- object detection | object recognition (skor 0.8954): Pasangan memiliki konsep, model, komponen, metrik, atau cakupan spesifik yang berbeda (bukan sekadar variasi penulisan atau singkatan).
- Arduino | Arduino UNO (skor 0.8884): Pasangan memiliki konsep, model, komponen, metrik, atau cakupan spesifik yang berbeda (bukan sekadar variasi penulisan atau singkatan).
- algorithmic estimation | estimation algorithms (skor 0.887): Pasangan memiliki konsep, model, komponen, metrik, atau cakupan spesifik yang berbeda (bukan sekadar variasi penulisan atau singkatan).
- guidance algorithms | navigation algorithms (skor 0.8826): Pasangan memiliki konsep, model, komponen, metrik, atau cakupan spesifik yang berbeda (bukan sekadar variasi penulisan atau singkatan).

## Antrean tinjau manusia
- Masked Language Modeling (MLM) | MLM (Masked Language Modeling) (skor 0.9716, singkatan): Pasangan singkatan dan bentuk lengkapnya yang merepresentasikan konsep yang sama. -> gabung
- Artificial Intelligence (AI) | Kecerdasan Buatan (AI) (skor 0.9181, lain): Pasangan singkatan dan bentuk lengkapnya yang merepresentasikan konsep yang sama. -> gabung
- Internet of Things (IoT) | IoT (skor 0.8611, singkatan): Pasangan singkatan dan bentuk lengkapnya yang merepresentasikan konsep yang sama. -> gabung
- Support Vector Machine (SVM) | SVM (skor 0.8065, singkatan): Pasangan singkatan dan bentuk lengkapnya yang merepresentasikan konsep yang sama. -> gabung
- analisis sentimen | Sentiment Analysis (skor 0.8955, lain): Pasangan terjemahan lintas bahasa (Bahasa Indonesia dan Bahasa Inggris) untuk konsep yang sama. -> gabung
- Big Data | data besar (skor 0.8439, lain): Pasangan terjemahan lintas bahasa (Bahasa Indonesia dan Bahasa Inggris) untuk konsep yang sama. -> gabung
- early stop | early stopping (skor 0.9786, lain): Variasi frasa atau penulisan yang merujuk pada konsep pelabelan sentimen atau penghentian dini yang sama. -> gabung
- Lexicon-based sentiment labeling | Sentiment Lexicon-based Labeling (skor 0.9759, lain): Variasi frasa atau penulisan yang merujuk pada konsep pelabelan sentimen atau penghentian dini yang sama. -> usang (istilah sudah digabung)
- Lexicon-based sentiment labeling | sentiment lexicon -based labeling (skor 0.9667, lain): Variasi frasa atau penulisan yang merujuk pada konsep pelabelan sentimen atau penghentian dini yang sama. -> gabung
- Fine-Grained Sentiment Label | fine-grained sentiment labeling (skor 0.8436, lain): Variasi frasa atau penulisan yang merujuk pada konsep pelabelan sentimen atau penghentian dini yang sama. -> bukan duplikat
- lexicon-based labeling strategy | sentiment lexicon -based labeling (skor 0.8069, lain): Variasi frasa atau penulisan yang merujuk pada konsep pelabelan sentimen atau penghentian dini yang sama. -> bukan duplikat
- IndoBERT-Sentiment-SmSA | IndoBERT-SmSA (skor 0.8257, lain): Variasi penulisan atau singkatan nama model IndoBERT / BERT-Indo-SmSA yang merujuk pada entitas yang sama. -> bukan duplikat
- BERT-Indo-SmSA | IndoBERT-SmSA (skor 0.819, lain): Variasi penulisan atau singkatan nama model IndoBERT / BERT-Indo-SmSA yang merujuk pada entitas yang sama. -> bukan duplikat
- BERT-Indo-SmSA | BERT-Indonesian-SmSA (skor 0.8062, lain): Variasi penulisan atau singkatan nama model IndoBERT / BERT-Indo-SmSA yang merujuk pada entitas yang sama. -> gabung
- Fine-tune threshold | Threshold fine-tuning (skor 0.8251, lain): Variasi urutan kata (frasa sinonim) untuk konsep penyetelan ambang batas. -> gabung

## Ringkasan akhir dari agent (angka SEBELUM peninjauan manusia)
Berikut adalah ringkasan proses pembersihan glosarium riset:

- **Jumlah istilah awal:** 444
- **Jumlah istilah akhir:** 429
- **Jumlah digabung otomatis:** 15
- **Jumlah antrean tinjau:** 15
- **Jumlah ditolak:** 42