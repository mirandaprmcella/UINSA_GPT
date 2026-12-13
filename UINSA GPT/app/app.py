"""UinsaGPT — antarmuka chat Streamlit (model Transformer buatan sendiri).

Jalankan:  streamlit run app.py
"""
import streamlit as st
import torch

import uinsagpt_core as core

st.set_page_config(page_title="UinsaGPT", page_icon="🎓", layout="centered")
cfg = core.load_config()


@st.cache_resource(show_spinner="Memuat UinsaGPT (indeks dokumen + model Transformer)...")
def get_bot():
    return core.UinsaGPT(cfg["model_path"], cfg["tokenizer_path"], cfg["chunks_path"])


with st.sidebar:
    st.title("🎓 UinsaGPT")
    st.caption("Chatbot berbasis arsitektur **Transformer** (UinsaBERT, dilatih dari nol) yang menjawab "
               "pertanyaan seputar UIN Sunan Ampel Surabaya langsung dari dokumen resmi.")
    top_k = st.slider("Jumlah dokumen kandidat", 5, 40, 20)
    show_sources = st.toggle("Tampilkan sumber", value=True)
    st.caption(f"Perangkat: {'GPU ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    if st.button("🗑️ Hapus percakapan", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

bot = get_bot()


def render_sources(contexts, candidates=None):
    with st.expander(f"📚 Sumber ({len(contexts)})"):
        for i, ctx in enumerate(contexts, start=1):
            st.markdown(f"**[{i}] {core.format_source(ctx)}**")
            if str(ctx.get("source_url", "")).startswith("http"):
                st.caption(ctx["source_url"])
            st.text(ctx["text"][:600] + ("…" if len(ctx["text"]) > 600 else ""))


if not st.session_state.messages:
    st.info("Contoh: *Apa visi UINSA?* · *Kapan perkuliahan semester genap dimulai?* · "
            "*Siapa rektor UINSA?* · soal pilihan ganda juga bisa (tulis opsi A. B. C. D.)")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if show_sources and msg.get("contexts"):
            render_sources(msg["contexts"])

question = st.chat_input("Tanyakan apa saja tentang UINSA...")
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Membaca dokumen UINSA..."):
            res = bot.answer(question, history=history, top_k=top_k)
        text = core.format_answer(res)
        st.markdown(text)
        if show_sources and res.get("contexts"):
            render_sources(res["contexts"])
    st.session_state.messages.append({"role": "assistant", "content": text, "contexts": res.get("contexts", [])})
