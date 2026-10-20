
import json
import os
from collections import Counter
import streamlit as st
from glossary_extractor import build_glossary

st.set_page_config(
    page_title="Glosarium NLP",
    page_icon="📖",
    layout="wide",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": (
            "### 📖 Agent Ekstraksi Glosarium Otomatis\n"
            "Project UAS — AI Agent NLP Bidang Penelitian\n\n"
            "Dibangun dengan Python, LangChain, dan Google Gemini API (Free Tier).\n\n"
            "Dibuat oleh: *(isi nama kamu di sini)*"
        ),
    },
)

# ---------------------------------------------------------------------------
# CSS kustom - supaya tidak terlihat template Streamlit bawaan
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .main { background-color: #0f1116; }
    .block-container { padding-top: 2rem; max-width: 1100px; }

    .app-header {
        padding: 28px 32px;
        border-radius: 16px;
        background: linear-gradient(135deg, #1b2a4a 0%, #2d1b4a 100%);
        border: 1px solid rgba(255,255,255,0.08);
        margin-bottom: 24px;
    }
    .app-header h1 {
        font-size: 1.9rem; margin: 0 0 4px 0; color: #f5f5f7;
    }
    .app-header p {
        color: #a8b0c0; margin: 0; font-size: 0.95rem;
    }

    .stat-row { display: flex; gap: 14px; margin: 18px 0 26px 0; }
    .stat-card {
        flex: 1; padding: 16px 20px; border-radius: 12px;
        background: #171a23; border: 1px solid rgba(255,255,255,0.06);
    }
    .stat-card .num { font-size: 1.6rem; font-weight: 700; color: #7dd3fc; }
    .stat-card .label { font-size: 0.8rem; color: #8891a5; margin-top: 2px; }

    .term-card {
        padding: 16px 20px; margin-bottom: 10px; border-radius: 12px;
        background: #171a23; border: 1px solid rgba(255,255,255,0.06);
        transition: border-color 0.15s ease;
    }
    .term-card:hover { border-color: rgba(125,211,252,0.35); }
    .term-title {
        font-size: 1.05rem; font-weight: 600; color: #f0f2f7; margin-bottom: 6px;
    }
    .term-def { color: #c3c9d6; font-size: 0.92rem; line-height: 1.5; }
    .tag-row { margin-top: 10px; display: flex; flex-wrap: wrap; gap: 6px; }
    .tag {
        font-size: 0.72rem; padding: 3px 10px; border-radius: 999px;
        background: rgba(125,211,252,0.12); color: #7dd3fc;
        border: 1px solid rgba(125,211,252,0.25);
    }
    .tag-count {
        background: rgba(196,145,255,0.12); color: #c491ff;
        border: 1px solid rgba(196,145,255,0.25);
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="app-header">
    <h1>📖 Glosarium Riset Otomatis</h1>
    <p>NLP Agent — mengekstrak istilah teknis &amp; definisi dari kumpulan paper jurnal (Gemini API)</p>
</div>
""", unsafe_allow_html=True)

with st.expander("ℹ️ Cara pakai"):
    st.write(
        "Upload PDF jurnal lewat kotak di bawah (atau taruh manual di folder `papers/`), "
        "lalu klik tombol untuk membangun glosarium. Proses ini memanggil Gemini API (Free Tier) "
        "untuk tiap chunk, jadi memakan waktu beberapa menit tergantung jumlah PDF. Kalau kena "
        "rate limit, sistem akan otomatis menunggu & mencoba lagi (lihat log di terminal)."
    )

PAPERS_DIR = "papers"
os.makedirs(PAPERS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Upload PDF langsung dari browser
# ---------------------------------------------------------------------------
st.markdown("#### 📤 Upload PDF Jurnal")
uploaded_files = st.file_uploader(
    "Pilih satu atau beberapa file PDF",
    type=["pdf"],
    accept_multiple_files=True,
    label_visibility="collapsed",
)

if uploaded_files:
    for f in uploaded_files:
        save_path = os.path.join(PAPERS_DIR, f.name)
        with open(save_path, "wb") as out:
            out.write(f.getbuffer())
    st.success(f"{len(uploaded_files)} file berhasil disimpan ke folder papers/.")

# Tampilkan daftar PDF yang saat ini ada di folder papers/, dengan konfirmasi sebelum hapus
if "confirm_delete" not in st.session_state:
    st.session_state.confirm_delete = None

existing_pdfs = sorted([p for p in os.listdir(PAPERS_DIR) if p.lower().endswith(".pdf")])
if existing_pdfs:
    st.caption(f"📁 {len(existing_pdfs)} PDF saat ini siap diproses:")
    for pdf_name in existing_pdfs:
        if st.session_state.confirm_delete == pdf_name:
            # --- Mode konfirmasi: tampilkan peringatan + 2 tombol ---
            col_warn, col_yes, col_no = st.columns([4, 1, 1])
            col_warn.warning(f"Yakin hapus **{pdf_name}** permanen dari folder papers/?")
            if col_yes.button("Ya, Hapus", key=f"yes_{pdf_name}", type="primary"):
                os.remove(os.path.join(PAPERS_DIR, pdf_name))
                st.session_state.confirm_delete = None
                st.rerun()
            if col_no.button("Batal", key=f"no_{pdf_name}"):
                st.session_state.confirm_delete = None
                st.rerun()
        else:
            # --- Mode normal: nama file + tombol Hapus ---
            col_name, col_del = st.columns([5, 1])
            col_name.write(f"• {pdf_name}")
            if col_del.button("Hapus", key=f"del_{pdf_name}"):
                st.session_state.confirm_delete = pdf_name
                st.rerun()
else:
    st.caption("📁 Belum ada PDF di folder papers/. Upload dulu lewat kotak di atas.")

st.markdown("<br>", unsafe_allow_html=True)

if st.button("🔄  Bangun / Perbarui Glosarium", use_container_width=False):
    with st.spinner("Agent sedang membaca & mengekstrak istilah dari semua paper via Gemini..."):
        build_glossary()
    st.success("Glosarium berhasil dibangun! Cek terminal untuk detail proses & retry (jika ada).")

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Isi glosarium
# ---------------------------------------------------------------------------
if os.path.exists("glossary.json"):
    with open("glossary.json", "r", encoding="utf-8") as f:
        glossary = json.load(f)

    # Kumpulkan daftar semua file sumber unik, untuk filter
    all_sources = sorted({src for item in glossary for src in item["sumber_file"]})
    total_occurrences = sum(item["jumlah_kemunculan"] for item in glossary)

    # --- Ringkasan statistik ---
    st.markdown(f"""
    <div class="stat-row">
        <div class="stat-card"><div class="num">{len(glossary)}</div><div class="label">Istilah unik</div></div>
        <div class="stat-card"><div class="num">{len(all_sources)}</div><div class="label">Paper diproses</div></div>
        <div class="stat-card"><div class="num">{total_occurrences}</div><div class="label">Total kemunculan</div></div>
    </div>
    """, unsafe_allow_html=True)

    # --- Lompat cepat ke istilah tertentu (mengetik = filter, seperti address bar browser) ---
    all_terms_sorted = sorted(glossary, key=lambda x: x["term"].lower())
    term_labels = ["-- ketik untuk cari istilah --"] + [g["term"] for g in all_terms_sorted]
    quick_pick = st.selectbox(
        "⚡ Lompat cepat ke istilah (ketik beberapa huruf, lalu pilih dari daftar)",
        term_labels,
        index=0,
    )

    # --- Filter & pencarian biasa (tetap ada, untuk cari lewat isi definisi juga) ---
    col_search, col_filter = st.columns([2, 1])
    with col_search:
        search_query = st.text_input("🔍 Atau cari istilah/kata dalam definisi", placeholder="misal: attention, sentimen...")
    with col_filter:
        source_filter = st.selectbox("📄 Filter sumber paper", ["Semua paper"] + all_sources)

    if quick_pick != term_labels[0]:
        # Kalau user memilih dari dropdown lompat cepat, tampilkan HANYA istilah itu
        filtered = [g for g in glossary if g["term"] == quick_pick]
    else:
        filtered = glossary
        if search_query:
            q = search_query.lower()
            filtered = [g for g in filtered if q in g["term"].lower() or q in g["definition"].lower()]
        if source_filter != "Semua paper":
            filtered = [g for g in filtered if source_filter in g["sumber_file"]]

    st.caption(f"Menampilkan {len(filtered)} dari {len(glossary)} istilah")

    # --- Render sebagai kartu, bukan expander bawaan ---
    for item in filtered:
        sources_html = "".join(f'<span class="tag">{s}</span>' for s in item["sumber_file"])
        st.markdown(f"""
        <div class="term-card">
            <div class="term-title">{item['term']}</div>
            <div class="term-def">{item['definition']}</div>
            <div class="tag-row">
                {sources_html}
                <span class="tag tag-count">{item['jumlah_kemunculan']}x muncul</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    if not filtered:
        st.info("Tidak ada istilah yang cocok dengan pencarian/filter kamu.")

else:
    st.warning("Belum ada glosarium. Klik tombol di atas untuk membangunnya.")