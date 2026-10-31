import os

try:
    from transformers import AutoTokenizer
except ImportError:
    raise SystemExit("Library 'transformers' belum terpasang. Jalankan: pip install transformers")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output_uts")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_NAME = "sentence-transformers/LaBSE"
print(f"Memuat tokenizer {MODEL_NAME}... (butuh internet saat pertama kali)")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print("Kelas tokenizer :", type(tokenizer).__name__)
print("Ukuran kosakata :", tokenizer.vocab_size)

# Contoh dari paper
SENTENCES = [
    "Sentiment Analysis",
    "analisis sentimen",
    "BERT",
    "BERT Model",
    "Sentiment analysis on big data across multiple platforms in Indonesia presents significant challenges",
]

lines = []


def log(text=""):
    print(text)
    lines.append(text)


log("=== 1. WordPiece: teks -> token -> ID ===")
for sentence in SENTENCES:
    tokens = tokenizer.tokenize(sentence)
    ids = tokenizer.convert_tokens_to_ids(tokens)
    log(f"\nTeks asli      : {sentence}")
    log(f"Token WordPiece: {tokens}")
    log(f"Token ID       : {ids}")
    log("Pemecahan per kata:")
    for word in sentence.split():
        log(f"   '{word}' -> {tokenizer.tokenize(word)}")

log("\n=== 2. Perbandingan WordPiece vs tokenisasi per-kata ===")
wp_unique, word_unique = set(), set()
wp_total = word_total = 0
for sentence in SENTENCES:
    wp_tokens = tokenizer.tokenize(sentence)
    words = sentence.split()
    wp_unique.update(wp_tokens)
    word_unique.update(words)
    wp_total += len(wp_tokens)
    word_total += len(words)

log(f"Token unik WordPiece : {len(wp_unique)}")
log(f"Token unik per-kata  : {len(word_unique)}")
log(f"Total token WordPiece: {wp_total}")
log(f"Total token per-kata : {word_total}")

out_path = os.path.join(OUTPUT_DIR, "F_wordpiece_demo.txt")
with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"\n[SELESAI] Hasil tersimpan di {out_path}")
