"""
load_documents.py
Tahap 1: Membaca semua PDF jurnal dan memecahnya jadi chunk.

Catatan: berbeda dari project "Agent Peringkas Jurnal" sebelumnya, di sini
kita TIDAK butuh vector database. Karena tujuannya bukan mencari jawaban
atas pertanyaan tertentu (retrieval by query), melainkan memproses SEMUA
chunk secara menyeluruh untuk ekstraksi istilah. Jadi struktur datanya
lebih sederhana: cukup list dokumen biasa.
"""

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

PAPERS_DIR = "papers"  # folder tempat kamu taruh PDF jurnal


def load_all_pdfs(folder_path: str):
    """Baca semua file PDF di dalam folder dan gabungkan jadi satu list dokumen."""
    all_docs = []
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".pdf"):
            file_path = os.path.join(folder_path, filename)
            print(f"[LOAD] Membaca: {filename}")
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            for d in docs:
                d.metadata["source_file"] = filename
            all_docs.extend(docs)
    return all_docs


def load_and_chunk(chunk_size: int = 1200, chunk_overlap: int = 100):
    """Load semua PDF lalu pecah jadi chunk siap diproses untuk ekstraksi istilah."""
    if not os.path.exists(PAPERS_DIR):
        os.makedirs(PAPERS_DIR)
        print(f"[INFO] Folder '{PAPERS_DIR}' dibuat. Taruh PDF jurnal kamu di sana lalu jalankan ulang.")
        return []

    documents = load_all_pdfs(PAPERS_DIR)
    if not documents:
        print("[WARNING] Tidak ada PDF ditemukan di folder papers/. Tambahkan file dulu.")
        return []

    print(f"[LOAD] Total {len(documents)} halaman terbaca dari semua PDF.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    print(f"[LOAD] Dokumen dipecah menjadi {len(chunks)} chunk siap diproses.")
    return chunks


if __name__ == "__main__":
    chunks = load_and_chunk()
    print(f"\nContoh chunk pertama:\n{chunks[0].page_content[:300] if chunks else 'Tidak ada chunk.'}")
