from sentence_transformers import SentenceTransformer, util

MODEL_NAME = "sentence-transformers/LaBSE"
model = SentenceTransformer(MODEL_NAME)

teks = ["Sentiment Analysis", "analisis sentimen", "BERT", "BERT Model"]
vektor = model.encode(teks)

print("Bentuk matriks embedding:", vektor.shape)
print("Sentiment Analysis vs analisis sentimen:", float(util.cos_sim(vektor[0], vektor[1])))
print("BERT vs BERT Model:", float(util.cos_sim(vektor[2], vektor[3])))