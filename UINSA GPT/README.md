# UinsaGPT

Chatbot informasi **UIN Sunan Ampel Surabaya (UINSA)** berbasis arsitektur Transformer untuk Final Project Text Analytics, dengan dua pendekatan model:
1. **MiniGPT from scratch**
2. **Pretrained LLM + Hybrid RAG**

Dilengkapi antarmuka lokal menggunakan **Streamlit**.

## Struktur Proyek

- `data/raw/pdfs/` — File PDF resmi UINSA yang dikumpulkan tim (diabaikan oleh Git).
- `data/raw/web/` — Hasil scraping mentah per halaman dalam format JSON.
- `data/raw/manual/` — Dokumen teks/markdown tambahan manual (glosarium singkatan, info 2 kampus, dll.).
- `data/processed/` — Output korpus bersih (`corpus_uinsa.jsonl`) dan dataset Q&A.
- `notebooks/` — Notebook `.ipynb` untuk eksperimen lokal maupun Google Colab.
- `src/` — Modul Python reusable (retriever, arsitektur MiniGPT, dan RAG engine).
- `models/` — Bobot model lokal hasil unduhan dari Google Drive (diabaikan oleh Git).
- `requirements_local.txt` — Dependensi lokal untuk tahap data collection dan notebook.

## Setup Lingkungan Lokal

```powershell
# Aktivasi virtual environment
.\.venv\Scripts\Activate.ps1

# Jalankan Jupyter atau pilih kernel "UinsaGPT (.venv)" di editor/notebook
jupyter notebook
```
