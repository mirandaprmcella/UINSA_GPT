"""UinsaGPT core (versi 2) — 100% model Transformer buatan sendiri.

Arsitektur sistem:
1. Chunking dokumen korpus UINSA (dengan nomor halaman untuk sitasi).
2. Retriever BM25 (algoritma pencarian klasik, bukan model) dengan stemming Bahasa Indonesia.
3. UinsaBERT: Transformer ENCODER yang dilatih dari nol:
   a. Pretraining Masked Language Modeling (MLM) pada korpus UINSA.
   b. Fine-tuning Extractive Question Answering + Relevance Ranking:
      - head QA memprediksi posisi awal & akhir jawaban di dalam dokumen,
      - head relevansi menilai apakah potongan dokumen benar-benar memuat jawaban.
4. Generator dataset tanya-jawab sintetis dari korpus (tanpa model lain).
5. Pipeline jawaban: retrieval -> UinsaBERT membaca kandidat -> jawaban + kalimat bukti + sumber.

Karena jawaban selalu DISALIN dari dokumen resmi, model tidak bisa mengarang fakta.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

APP_DIR = Path(__file__).resolve().parent
NOT_FOUND_MSG = "Maaf, informasi tersebut tidak ditemukan dalam dokumen UINSA yang saya miliki."


# =====================================================================
# 0. KONFIGURASI
# =====================================================================
def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else APP_DIR / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    root = Path(os.environ.get("UINSAGPT_ROOT", cfg["project_root"]))
    for key, val in list(cfg.items()):
        if key.endswith("_path") and val and not Path(val).is_absolute():
            cfg[key] = str(root / val)
    cfg["project_root"] = str(root)
    return cfg


# =====================================================================
# 1. CHUNKING
# =====================================================================
PAGE_MARKER_RE = re.compile(r"\[Halaman (\d+)\]\n?")


def split_pages(content: str) -> list[tuple[int | None, str]]:
    parts = PAGE_MARKER_RE.split(content)
    if len(parts) == 1:
        return [(None, content)]
    pages = []
    if parts[0].strip():
        pages.append((None, parts[0]))
    for i in range(1, len(parts) - 1, 2):
        pages.append((int(parts[i]), parts[i + 1]))
    return pages


def _iter_units(content: str, chunk_words: int):
    for page, text in split_pages(content):
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if not para:
                continue
            n_words = len(para.split())
            if n_words <= chunk_words:
                yield page, para, n_words
                continue
            buf, n = [], 0
            for line in para.split("\n"):
                lw = line.split()
                if not lw:
                    continue
                if len(lw) > chunk_words:
                    if buf:
                        yield page, "\n".join(buf), n
                        buf, n = [], 0
                    for i in range(0, len(lw), chunk_words):
                        piece = lw[i:i + chunk_words]
                        yield page, " ".join(piece), len(piece)
                    continue
                if buf and n + len(lw) > chunk_words:
                    yield page, "\n".join(buf), n
                    buf, n = [], 0
                buf.append(line)
                n += len(lw)
            if buf:
                yield page, "\n".join(buf), n


def chunk_document(rec: dict, chunk_words: int = 150, overlap_words: int = 30) -> list[dict]:
    chunks: list[dict] = []
    title = (rec.get("title") or "").strip()

    def emit(units):
        pages = [u[0] for u in units if u[0] is not None]
        text = "\n\n".join(u[1] for u in units).strip()
        if len(text) < 40:
            return
        chunks.append({
            "chunk_id": f"{rec.get('doc_id', 'doc')}_c{len(chunks):04d}",
            "doc_id": rec.get("doc_id"),
            "title": title,
            "source_type": rec.get("source_type"),
            "category": rec.get("category"),
            "source_url": rec.get("source_url"),
            "page_start": min(pages) if pages else None,
            "page_end": max(pages) if pages else None,
            "text": text,
        })

    cur, cur_n = [], 0
    for unit in _iter_units(rec.get("content", ""), chunk_words):
        if cur and cur_n + unit[2] > chunk_words:
            emit(cur)
            keep, k = [], 0
            for u in reversed(cur):
                if k + u[2] > overlap_words:
                    break
                keep.insert(0, u)
                k += u[2]
            cur, cur_n = keep, k
        cur.append(unit)
        cur_n += unit[2]
    if cur:
        emit(cur)
    return chunks


def faq_to_chunks(qa_records: list[dict]) -> list[dict]:
    """Tanya-jawab kurasi tim dijadikan dokumen tersendiri agar bisa ditemukan & dibaca model."""
    out = []
    for i, r in enumerate(qa_records):
        q, a = (r.get("question") or "").strip(), (r.get("answer") or "").strip()
        if not q or not a:
            continue
        out.append({
            "chunk_id": f"faq_{i:05d}", "doc_id": f"faq_{i:05d}", "title": "FAQ UINSA",
            "source_type": "faq", "category": "faq", "source_url": r.get("source", "FAQ tim"),
            "page_start": None, "page_end": None,
            "text": f"Pertanyaan: {q}\nJawaban: {a}",
        })
    return out


# =====================================================================
# 2. RETRIEVER BM25 (dengan stemming Bahasa Indonesia)
# =====================================================================
ID_STOPWORDS = set("""
yang dan di ke dari untuk dengan pada adalah ini itu atau dalam oleh sebagai akan juga tidak ada
apa apakah siapa bagaimana berapa kapan dimana mana manakah yaitu yakni tersebut para bagi karena serta saja
sudah telah dapat bisa kah lah pun nya se tentang the of and to in a an is are jelaskan sebutkan
merupakan ialah maka agar harus dimaksud pengertian saat sejak hingga sampai antara setiap tiap
""".split())

_SUFFIXES = ("kannya", "annya", "nya", "kan", "an", "lah", "kah", "i")
_PREFIXES = ("meng", "meny", "mem", "men", "me", "peng", "peny", "pem", "pen", "per", "pe", "ber", "ter", "di",
             "ke", "se")


@lru_cache(maxsize=500_000)
def stem_word(w: str) -> str:
    """Stemmer Bahasa Indonesia ringan berbasis aturan (cepat). Dipakai identik untuk dokumen & pertanyaan,
    jadi konsistensi lebih penting daripada kebenaran linguistik (perkuliahan, kuliah, berkuliah -> kuliah)."""
    if len(w) <= 4 or not w.isalpha():
        return w
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            w = w[: -len(suf)]
            break
    for pre in _PREFIXES:
        if w.startswith(pre) and len(w) - len(pre) >= 4:
            return w[len(pre):]
    return w


def analyze(text: str) -> list[str]:
    """Tokenisasi untuk BM25: huruf kecil, buang stopword, stemming, plus bigram."""
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in ID_STOPWORDS]
    stems = [stem_word(w) for w in words]
    return stems + [f"{a}_{b}" for a, b in zip(stems, stems[1:])]


class BM25Index:
    """BM25 berbasis matriks sparse (scipy) sehingga ribuan query bisa dicari sekaligus."""

    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        from scipy.sparse import csr_matrix

        self.vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        for i, toks in enumerate(docs_tokens):
            for t, c in Counter(toks).items():
                j = self.vocab.setdefault(t, len(self.vocab))
                rows.append(i)
                cols.append(j)
                vals.append(c)
        n_docs, n_vocab = len(docs_tokens), len(self.vocab)
        rows, cols = np.array(rows), np.array(cols)
        tf = np.array(vals, dtype=np.float32)
        dl = np.array([max(len(t), 1) for t in docs_tokens], dtype=np.float32)
        df = np.bincount(cols, minlength=n_vocab).astype(np.float32)
        idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        w = idf[cols] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl[rows] / dl.mean()))
        self.W_T = csr_matrix((w, (cols, rows)), shape=(n_vocab, n_docs)).tocsr()  # vocab x docs
        self.n_docs = n_docs

    def _query_matrix(self, queries_tokens):
        from scipy.sparse import csr_matrix

        rows, cols = [], []
        for i, toks in enumerate(queries_tokens):
            for t in set(toks):
                j = self.vocab.get(t)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
        return csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                          shape=(len(queries_tokens), len(self.vocab)))

    def scores_batch(self, queries_tokens) -> np.ndarray:
        return (self._query_matrix(queries_tokens) @ self.W_T).toarray()


class Retriever:
    def __init__(self, chunks: list[dict] | str | Path, faq_boost: float = 1.3):
        if not isinstance(chunks, list):
            with open(chunks, encoding="utf-8") as f:
                chunks = [json.loads(line) for line in f if line.strip()]
        self.chunks = chunks
        docs_tokens = [analyze(c.get("title", "")) + analyze(c["text"]) for c in chunks]
        self.index = BM25Index(docs_tokens)
        self.boost = np.array([faq_boost if c.get("source_type") == "faq" else 1.0 for c in chunks],
                              dtype=np.float32)

    def search_ids(self, queries: list[str], top_k: int = 20, batch: int = 1024) -> list[list[tuple[int, float]]]:
        out = []
        for b in range(0, len(queries), batch):
            sc = self.index.scores_batch([analyze(q) for q in queries[b:b + batch]]) * self.boost
            k = min(top_k, sc.shape[1])
            top = np.argpartition(-sc, k - 1, axis=1)[:, :k]
            for r in range(sc.shape[0]):
                idx = top[r][np.argsort(-sc[r, top[r]])]
                out.append([(int(i), float(sc[r, i])) for i in idx if sc[r, i] > 0])
        return out

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        return [{**self.chunks[i], "bm25": s} for i, s in self.search_ids([query], top_k)[0]]


def format_source(ctx: dict) -> str:
    title = ctx.get("title") or ctx.get("source_url") or ctx.get("doc_id")
    a, b = ctx.get("page_start"), ctx.get("page_end")
    if a is None:
        return title
    return f"{title} (hal. {a})" if a == b else f"{title} (hal. {a}–{b})"


# =====================================================================
# 3. UINSABERT — TRANSFORMER ENCODER DARI NOL
# =====================================================================
@dataclass
class EncoderConfig:
    vocab_size: int = 16000
    max_len: int = 384
    n_layer: int = 6
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1


class SelfAttention(nn.Module):
    """Multi-head self-attention dua arah: Attention(Q,K,V) = softmax(QK^T/sqrt(d_k) + mask_padding) V."""

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x, attn_mask):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        hs = C // self.n_head
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.resid_drop(self.proj(y.transpose(1, 2).contiguous().view(B, T, C)))


class EncoderBlock(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = SelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ffn = nn.Sequential(nn.Linear(cfg.n_embd, 4 * cfg.n_embd), nn.GELU(),
                                 nn.Linear(4 * cfg.n_embd, cfg.n_embd), nn.Dropout(cfg.dropout))

    def forward(self, x, attn_mask):
        x = x + self.attn(self.ln1(x), attn_mask)
        return x + self.ffn(self.ln2(x))


class UinsaBERT(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.n_embd)
        self.type_emb = nn.Embedding(2, cfg.n_embd)
        self.emb_ln = nn.LayerNorm(cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([EncoderBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        # head MLM (bobot output diikat dengan embedding token)
        self.mlm_dense = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.mlm_ln = nn.LayerNorm(cfg.n_embd)
        self.mlm_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        # head Question Answering (awal & akhir jawaban) dan head relevansi
        self.qa_head = nn.Linear(cfg.n_embd, 2)
        self.rel_head = nn.Sequential(nn.Linear(cfg.n_embd, cfg.n_embd), nn.Tanh(),
                                      nn.Dropout(cfg.dropout), nn.Linear(cfg.n_embd, 1))
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode(self, ids, types, mask):
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device)
        x = self.drop(self.emb_ln(self.tok_emb(ids) + self.pos_emb(pos) + self.type_emb(types)))
        attn_mask = mask[:, None, None, :].bool()
        for blk in self.blocks:
            x = blk(x, attn_mask)
        return self.ln_f(x)

    def mlm_logits(self, h):
        h = self.mlm_ln(F.gelu(self.mlm_dense(h)))
        return F.linear(h, self.tok_emb.weight, self.mlm_bias)

    def qa_logits(self, h, allowed):
        logits = self.qa_head(h).float()
        neg = torch.finfo(logits.dtype).min / 2
        start = logits[..., 0].masked_fill(~allowed, neg)
        end = logits[..., 1].masked_fill(~allowed, neg)
        return start, end

    def rel_logits(self, h):
        return self.rel_head(h[:, 0]).squeeze(-1).float()


def set_checkpoint_weights(path, weights: dict, device="cpu"):
    """Menyimpan bobot penggabungan skor (hasil tuning) ke dalam checkpoint."""
    ckpt = torch.load(path, map_location=device)
    ckpt["weights"] = weights
    torch.save(ckpt, path)


def save_model(model: UinsaBERT, path, extra: dict | None = None):
    torch.save({"config": asdict(model.cfg), "model": model.state_dict(), **(extra or {})}, path)


def load_model(path, device="cpu") -> tuple[UinsaBERT, dict]:
    ckpt = torch.load(path, map_location=device)
    model = UinsaBERT(EncoderConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


# =====================================================================
# 4. TOKENIZER & FITUR INPUT
# =====================================================================
class TokHelper:
    """Pembungkus WordPiece tokenizer + cache encoding konteks."""

    def __init__(self, tokenizer_path):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.cls = self.tok.token_to_id("[CLS]")
        self.sep = self.tok.token_to_id("[SEP]")
        self.pad = self.tok.token_to_id("[PAD]")
        self.mask = self.tok.token_to_id("[MASK]")
        self.vocab_size = self.tok.get_vocab_size()
        self._cache: dict[str, tuple[list[int], list[tuple[int, int]]]] = {}

    def encode_text(self, text: str, key: str | None = None):
        if key is not None and key in self._cache:
            return self._cache[key]
        enc = self.tok.encode(text, add_special_tokens=False)
        out = (enc.ids, enc.offsets)
        if key is not None:
            self._cache[key] = out
        return out

    def encode_questions(self, questions: list[str], max_q: int) -> list[list[int]]:
        return [e.ids[:max_q] for e in self.tok.encode_batch(questions, add_special_tokens=False)]


def build_pair(th: TokHelper, q_ids, ctx_ids, w0, L):
    ids = [th.cls] + q_ids + [th.sep] + ctx_ids[w0:w0 + L] + [th.sep]
    types = [0] * (len(q_ids) + 2) + [1] * (len(ids) - len(q_ids) - 2)
    return ids, types, len(q_ids) + 2  # offset posisi token konteks pertama


def char_to_token_span(offsets, a_s, a_e):
    ts = te = None
    for i, (s, e) in enumerate(offsets):
        if ts is None and e > a_s:
            ts = i
        if s < a_e:
            te = i
    if ts is None or te is None or te < ts:
        return None
    return ts, te


def collate(batch, pad_id, device):
    """batch: list of dict(ids, types, [start, end, rel]). Padding dinamis + mask posisi boleh-jawab."""
    T = max(len(b["ids"]) for b in batch)
    n = len(batch)
    ids = torch.full((n, T), pad_id, dtype=torch.long)
    types = torch.zeros((n, T), dtype=torch.long)
    mask = torch.zeros((n, T), dtype=torch.bool)
    allowed = torch.zeros((n, T), dtype=torch.bool)
    for i, b in enumerate(batch):
        L = len(b["ids"])
        ids[i, :L] = torch.as_tensor(np.asarray(b["ids"]), dtype=torch.long)
        types[i, :L] = torch.as_tensor(np.asarray(b["types"]), dtype=torch.long)
        mask[i, :L] = True
        allowed[i, :L - 1] = types[i, :L - 1].bool()   # token konteks (tanpa [SEP] terakhir)
        allowed[i, 0] = True                           # [CLS] = "tidak ada jawaban di sini"
    out = {"ids": ids, "types": types, "mask": mask, "allowed": allowed}
    if "start" in batch[0]:
        out["start"] = torch.tensor([b["start"] for b in batch])
        out["end"] = torch.tensor([b["end"] for b in batch])
        out["rel"] = torch.tensor([float(b["rel"]) for b in batch])
    return {k: v.to(device) for k, v in out.items()}


# =====================================================================
# 5. GENERATOR DATASET TANYA-JAWAB SINTETIS (tanpa model lain)
# =====================================================================
MONTHS = ["januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus", "september",
          "oktober", "november", "desember"]
_MP = "|".join(MONTHS)
DATE_RE = re.compile(
    rf"\b(?:\d{{1,2}}\s*(?:-|–|s\.?\s?d\.?|sampai|hingga)\s*)?\d{{1,2}}\s+(?:{_MP})(?:\s+\d{{4}})?"
    rf"(?:\s*(?:-|–|s\.?\s?d\.?|sampai|hingga)\s*\d{{1,2}}\s+(?:{_MP})\s+\d{{4}})?\b"
    rf"|\b(?:{_MP})\s+\d{{4}}\b", re.I)
YEAR_RE = re.compile(r"\btahun\s+((?:19|20)\d{2})\b", re.I)
NUM_RE = re.compile(
    r"(?<![\w.])(?:Rp\.?\s?)?\d+(?:[.,]\d+)?(?:\s?%|\s+(?:persen|sks|semester|tahun|bulan|minggu|hari|jam|menit|"
    r"fakultas|program studi|prodi|jurusan|mahasiswa|dosen|orang|unit|buah|juta|miliar|ribu|kali|halaman|lembar))?"
    r"(?![\w.]\d)", re.I)
PERSON_RE = re.compile(
    r"\b(?:Prof\.|Dr\.|Drs\.|Dra\.|Ir\.|K\.?H\.|H\.|Hj\.)(?:\s?(?:Prof\.|Dr\.|Drs\.|Dra\.|Ir\.|K\.?H\.|H\.|Hj\.))*"
    r"\s?[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*){0,5}(?:,\s?[A-Z][\w.]{0,10}\.?(?:\s?[A-Z][\w.]{0,6})?){0,4}")
DEF_RE = re.compile(r"^(?:yang dimaksud dengan\s+)?(?P<x>[^,;:]{3,80}?)\s+(?:adalah|merupakan|ialah|yaitu|yakni)\s+"
                    r"(?P<y>.{5,})$", re.I)
KV_RE = re.compile(r"^\s*(?P<k>[A-Za-z][\w /&()'’.-]{2,60}?)\s*:\s*(?P<v>\S.{2,})$")
ABBR = set("prof dr drs dra ir h hj kh k no jl st s m ag pd hum si sos ak se mm dll dsb tgl hlm vol a b c d e "
           "i ii iii iv v vi vii viii ix x th kec kab".split())
NUM_LABEL_WORDS = {"pasal", "bab", "bagian", "butir", "ayat", "angka", "nomor", "no", "tabel", "gambar", "lampiran",
                   "halaman", "hal", "poin", "huruf", "lembar", "standar", "indikator", "sasaran", "langkah", "tahap"}
CONNECT = {"dan", "dari", "di", "&", "bin", "binti", "al", "untuk", "pada", "dalam"}
LEADING_DROP = {"pada", "tanggal", "tahun", "sejak", "sebanyak", "sebesar", "selama", "oleh", "yaitu", "adalah",
                "yakni", "di", "ke", "dari", "sekitar", "ialah", "merupakan", "sampai", "hingga", "bulan"}
WH = {  # tipe jawaban -> (kata tanya di tempat, kata tanya di depan)
    "date": ("kapan", "Kapan"), "year": ("berapa", "Kapan"), "num": ("berapa", "Berapa"),
    "person": ("siapa", "Siapa"), "ent": ("apa", "Apa"),
}


def iter_sentences(text: str):
    """Membagi teks menjadi kalimat (start, end) dengan memperhatikan singkatan (Prof., Dr., No., dll)."""
    for line_m in re.finditer(r"[^\n]+", text):
        line, base, start = line_m.group(), line_m.start(), 0
        for m in re.finditer(r"[.!?]\s+(?=[A-Z0-9\"“(])", line):
            prev = re.findall(r"([A-Za-z]+)$", line[:m.start()])
            if prev and (prev[0].lower() in ABBR or len(prev[0]) == 1
                         or (prev[0][0].isupper() and prev[0][1:].islower() and len(prev[0]) <= 4)):
                continue
            seg = line[start:m.start() + 1]
            if seg.strip():
                yield base + start, base + m.start() + 1
            start = m.end()
        if line[start:].strip():
            yield base + start, base + len(line)


def _content_words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in ID_STOPWORDS]


def _trim_span(text, s, e):
    while e > s and text[e - 1] in " ,;:.)\"”’'":
        if text[e - 1] == "." and re.search(r"\b[A-Z][a-z]{0,3}\.$", text[s:e]):
            break
        e -= 1
    while s < e and text[s] in " ,;:(\"“‘'":
        s += 1
    return s, e


def _make_question(sent: str, s: int, e: int, kind: str, rng: random.Random) -> str:
    wh_in, wh_front = WH[kind]
    lw_all, rw = sent[:s].split(), sent[e:].split()[:10]
    lw = lw_all if len(lw_all) <= 22 else lw_all[:6] + lw_all[-12:]   # pertahankan subjek di awal kalimat
    right = " ".join(rw).rstrip(".;:,")
    if lw and rng.random() < 0.5:
        q = " ".join(lw + [wh_in] + ([right] if right else []))
    else:
        while lw and lw[-1].lower().strip(",") in LEADING_DROP:
            lw.pop()
        body = " ".join(lw + ([right] if right else []))
        q = f"{wh_front} {body}"
    q = re.sub(r"\s+", " ", q).strip(" ,.;:-")
    return q + "?"


def _add_subject(q: str, title: str, rng: random.Random) -> str:
    """Pertanyaan asli biasanya menyebut subjek/dokumennya; tambahkan judul agar model belajar memilih dokumen."""
    short = re.split(r"\s+[-–|]\s+", title or "")[0].strip()
    words = short.split()
    if not words or len(words) > 8 or rng.random() > 0.5:
        return q
    key = [w for w in _content_words(short) if len(w) > 3]
    if key and all(w in q.lower() for w in key):
        return q
    return q.rstrip("?!. ") + rng.choice([f" di {short}?", f" menurut {short}?", f" pada {short}?"])


def _augment(q: str, rng: random.Random) -> str:
    """Augmentasi ringan agar model tahan terhadap variasi cara bertanya."""
    if rng.random() < 0.3:
        words = q.rstrip("?").split()
        keep = [w for i, w in enumerate(words) if i == 0 or rng.random() > 0.15]
        q = " ".join(keep) + "?"
    if rng.random() < 0.3:
        q = q.lower()
    return q


def _capital_spans(sent: str):
    words = list(re.finditer(r"[^\s,;:()\"“”]+", sent))
    i = 0
    while i < len(words):
        w = words[i].group()
        if i > 0 and w[:1].isupper() and not w.isupper():
            j = i
            while j + 1 < len(words):
                nxt = words[j + 1].group()
                if nxt[:1].isupper():
                    j += 1
                elif nxt.lower() in CONNECT and j + 2 < len(words) and words[j + 2].group()[:1].isupper():
                    j += 2
                else:
                    break
            if j > i:
                yield words[i].start(), words[j].end()
            i = j + 1
        else:
            i += 1


def _table_qas(text: str, title: str, rng: random.Random):
    lines = [(m.start(), m.group()) for m in re.finditer(r"[^\n]+", text)]
    header = None
    for pos, line in lines:
        if not line.lstrip().startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) or not c for c in cells):
            continue
        if header is None:
            header = cells
            continue
        nonempty = [(j, c) for j, c in enumerate(cells) if c]
        if len(nonempty) < 2:
            continue
        key_pos = next((n for n, (j, c) in enumerate(nonempty)
                        if re.search(r"[A-Za-z]{3,}", c) and (j >= len(header) or header[j].lower().strip(". ")
                                                              not in ("no", "nomor"))), None)
        if key_pos is None:
            continue
        key_j, key = nonempty[key_pos]
        if len(_content_words(key)) < 1:
            continue
        for j, c in nonempty[key_pos + 1:]:
            h = header[j] if j < len(header) else ""
            if not h or len(c) > 200 or c == key:
                continue
            if re.search(r"tanggal|waktu|jadwal|periode|pelaksanaan", h, re.I) or DATE_RE.search(c):
                wh = "Kapan"
            elif re.fullmatch(r"[\d.,%\s-]+", c):
                wh = "Berapa"
            else:
                wh = "Apa"
            q = f"{wh} {h.lower()} {key}?" if wh == "Apa" else f"{wh} {key}?"
            if rng.random() < 0.3:
                q = q[:-1] + f" menurut {title}?"
            off = line.find(c, line.find(key) + len(key))
            if off < 0:
                continue
            yield q, pos + off, pos + off + len(c), "table"


def generate_synthetic_qa(chunk: dict, rng: random.Random, max_per_chunk: int = 10) -> list[dict]:
    """Membuat pasangan (pertanyaan, posisi jawaban) dari satu chunk dengan aturan bahasa Indonesia."""
    text, title = chunk["text"], chunk.get("title", "")
    found: list[tuple[str, int, int, str]] = []
    found.extend(_table_qas(text, title, rng))

    lines = [(m.start(), m.group()) for m in re.finditer(r"[^\n]+", text)]
    for li, (pos, line) in enumerate(lines):
        if line.lstrip().startswith("|"):
            continue
        m = KV_RE.match(line)
        if m and len(m.group("k").split()) <= 6 and len(m.group("v").split()) <= 40:
            k = m.group("k").strip()
            s, e = _trim_span(text, pos + m.start("v"), pos + m.end("v"))
            if e - s > 1:
                found.append((rng.choice([f"Apa {k}?", f"{k}?", f"Sebutkan {k}!"]), s, e, "kv"))
        # judul pendek diikuti paragraf (mis. "Visi UIN Sunan Ampel Surabaya")
        words = line.split()
        if 1 <= len(words) <= 8 and not line.rstrip().endswith((".", ":", ",")) and li + 1 < len(lines):
            npos, nline = lines[li + 1]
            sents = list(iter_sentences(nline))
            if sents and not nline.lstrip().startswith("|") and len(nline.split()) >= 5:
                s, e = _trim_span(text, npos + sents[0][0], npos + sents[0][1])
                if 3 <= len(text[s:e].split()) <= 45 and _content_words(line):
                    head = line.strip(" #*")
                    opts = [f"Apa {head}?", f"Jelaskan {head}!", f"Bagaimana {head}?"]
                    if title and len(head.split()) <= 3:
                        opts += [f"Apa {head} {title}?", f"{head} menurut {title}?"]
                    found.append((rng.choice(opts), s, e, "heading"))

    for s0, e0 in iter_sentences(text):
        sent = text[s0:e0]
        if sent.lstrip().startswith("|"):
            continue
        n_words = len(sent.split())
        if n_words < 5 or n_words > 70:
            continue
        alpha = sum(ch.isalpha() for ch in sent) / max(len(sent), 1)
        if alpha < 0.6:
            continue
        upper_words = sum(1 for w in sent.split() if w.isupper() and len(w) > 2)
        if upper_words / n_words > 0.5:
            continue
        taken = []

        def add(kind, s, e):
            s, e = _trim_span(sent, s, e)
            if e - s < 1 or any(not (e <= a or s >= b) for a, b in taken):
                return
            ans = sent[s:e]
            if len(ans.split()) > 30:
                return
            q = _make_question(sent, s, e, kind, rng)
            if len(_content_words(q)) < 2:
                return
            taken.append((s, e))
            found.append((q, s0 + s, s0 + e, kind))

        for m in DATE_RE.finditer(sent):
            add("date", m.start(), m.end())
        for m in YEAR_RE.finditer(sent):
            add("year", m.start(1), m.end(1))
        for m in PERSON_RE.finditer(sent):
            add("person", m.start(), m.end())
        for m in NUM_RE.finditer(sent):
            if m.start() == 0 or not re.search(r"\d", m.group()):
                continue
            before = re.findall(r"[A-Za-z]+", sent[:m.start()])[-1:]
            if before and before[0].lower() in NUM_LABEL_WORDS:
                continue                                  # "Pasal 5", "Bab 3", "Tabel 2.1" bukan jawaban faktual
            if re.fullmatch(r"\d+\.\d+(?:\.\d+)+", m.group().strip()):
                continue
            add("num", m.start(), m.end())
        dm = DEF_RE.match(sent)
        if dm and len(dm.group("x").split()) <= 8 and not (
                set(re.findall(r"[a-z]+", dm.group("x").lower()))
                & {"bahwa", "menyatakan", "yang", "dalam", "dengan", "sebagai", "oleh", "untuk", "pada", "karena"}):
            x = dm.group("x").strip()
            ys = dm.start("y")
            y_words = list(re.finditer(r"\S+", sent[ys:]))[:30]
            ye = ys + y_words[-1].end()
            cut = re.search(r"[;]", sent[ys:ye])
            if cut:
                ye = ys + cut.start()
            s, e = _trim_span(sent, ys, ye)
            if e - s > 3:
                q = rng.choice([f"Apa yang dimaksud dengan {x}?", f"Apa itu {x}?", f"Jelaskan pengertian {x}!",
                                f"{x} adalah?"])
                found.append((q, s0 + s, s0 + e, "def"))
                taken.append((s, e))
        for s, e in _capital_spans(sent):
            add("ent", s, e)

    rng.shuffle(found)
    out, seen = [], set()
    for q, s, e, kind in found:
        key = (s, e)
        if key in seen or not text[s:e].strip():
            continue
        seen.add(key)
        q = _add_subject(q, title, rng)
        out.append({"question": _augment(q, rng), "answer": text[s:e], "answer_start": s, "answer_end": e,
                    "kind": kind, "chunk_id": chunk["chunk_id"]})
        if len(out) >= max_per_chunk:
            break
    return out


def norm_answer(s: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", " ", str(s).lower())
    return re.sub(r"\s+", " ", s).strip()


def locate_answer(context: str, answer: str, min_f1: float = 0.7):
    """Mencari posisi jawaban (yang mungkin sedikit berbeda penulisannya) di dalam konteks."""
    idx = context.lower().find(answer.lower().strip())
    if idx >= 0 and answer.strip():
        return idx, idx + len(answer.strip())
    words = list(re.finditer(r"\S+", context))
    a_toks = norm_answer(answer).split()
    if not a_toks or not words:
        return None
    a_cnt = Counter(a_toks)
    best, best_span = 0.0, None
    n = len(a_toks)
    for L in range(max(1, n - 3), n + 4):
        for i in range(0, max(1, len(words) - L + 1)):
            span_toks = norm_answer(" ".join(w.group() for w in words[i:i + L])).split()
            common = sum((Counter(span_toks) & a_cnt).values())
            if not common:
                continue
            p, r = common / len(span_toks), common / n
            f1 = 2 * p * r / (p + r)
            if f1 > best:
                best, best_span = f1, (words[i].start(), words[min(i + L, len(words)) - 1].end())
    return best_span if best >= min_f1 else None


def f1_score(pred: str, gold: str) -> float:
    p, g = norm_answer(pred).split(), norm_answer(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or not common:
        return float(p == g)
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


# =====================================================================
# 6. PEMBACA (READER) & PIPELINE JAWABAN
# =====================================================================
MC_OPT_RE = re.compile(r"(?:^|\s)\(?([A-Ea-e])[.)]\s+")
LIST_Q_RE = re.compile(r"\b(apa saja|siapa saja|sebutkan|apa-apa saja|daftar|macam|jenis-jenis|langkah|prosedur|"
                       r"tahapan|syarat)\b", re.I)


def parse_multiple_choice(question: str):
    marks = [m for m in MC_OPT_RE.finditer(question)]
    letters = [m.group(1).upper() for m in marks]
    for start in range(len(letters)):
        if letters[start] == "A":
            seq = marks[start:]
            expect = [chr(ord("A") + i) for i in range(len(seq))]
            if [m.group(1).upper() for m in seq] == expect and len(seq) >= 2:
                stem = question[:seq[0].start()].strip()
                opts = {}
                for i, m in enumerate(seq):
                    end = seq[i + 1].start() if i + 1 < len(seq) else len(question)
                    opts[expect[i]] = question[m.end():end].strip(" .;")
                return stem, opts
    return question, None


def retrieval_query(question: str, history: list[dict] | None = None) -> str:
    if history and len(question.split()) <= 6:
        prev = [m["content"] for m in history if m["role"] == "user"]
        if prev:
            return f"{prev[-1]} {question}"
    return question


def sentence_around(text: str, s: int, e: int, list_mode: bool = False, max_words: int = 90) -> str:
    if list_mode:
        a = text.rfind("\n\n", 0, s)
        b = text.find("\n\n", e)
        block = text[a + 2 if a >= 0 else 0: b if b >= 0 else len(text)].strip()
        words = block.split()
        return block if len(words) <= max_words else " ".join(words[:max_words]) + " …"
    for ss, ee in iter_sentences(text):
        if ss <= s < ee or (ss < e <= ee):
            last = ee
            for s2, e2 in iter_sentences(text):  # kalimat bisa berlanjut sampai akhir span
                if s2 < e <= e2:
                    last = max(last, e2)
            return text[ss:last].strip()
    return text[max(0, s - 150): e + 150].strip()


class UinsaGPT:
    """Pipeline lengkap: BM25 -> UinsaBERT (relevansi + ekstraksi jawaban) -> jawaban berbukti."""

    def __init__(self, model_path, tokenizer_path, chunks, device=None, weights: dict | None = None,
                 model: UinsaBERT | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model is not None:
            self.model, ckpt = model, {}
        else:
            self.model, ckpt = load_model(model_path, self.device)
        self.th = TokHelper(tokenizer_path)
        self.retriever = chunks if isinstance(chunks, Retriever) else Retriever(chunks)
        self.w = {"span": 1.0, "rel": 1.0, "bm25": 2.0, "null_margin": 0.0}
        self.w.update(ckpt.get("weights", {}))
        self.w.update(weights or {})
        self.max_q = 48
        self.stride = 128

    @torch.no_grad()
    def read(self, question: str, hits: list[dict], max_answer_tokens: int = 40, batch_size: int = 32):
        th, T = self.th, self.model.cfg.max_len
        q_ids = th.encode_questions([question], self.max_q)[0]
        L = T - len(q_ids) - 3
        feats = []
        for hi, ch in enumerate(hits):
            ids, offs = th.encode_text(ch["text"], key=ch["chunk_id"])
            w0 = 0
            while True:
                pair, types, off0 = build_pair(th, q_ids, ids, w0, L)
                feats.append({"ids": pair, "types": types, "hit": hi, "w0": w0, "off0": off0})
                if w0 + L >= len(ids):
                    break
                w0 += L - self.stride
        best_per_hit: dict[int, dict] = {}
        for b in range(0, len(feats), batch_size):
            fb = feats[b:b + batch_size]
            x = collate(fb, th.pad, self.device)
            h = self.model.encode(x["ids"], x["types"], x["mask"])
            st, en = self.model.qa_logits(h, x["allowed"])
            rel = self.model.rel_logits(h)
            for i, f in enumerate(fb):
                s_log, e_log = st[i], en[i]
                null = float(s_log[0] + e_log[0])
                s_log = s_log.clone(); e_log = e_log.clone()
                s_log[0] = e_log[0] = torch.finfo(s_log.dtype).min / 2
                top_s = torch.topk(s_log, k=min(20, s_log.numel())).indices.tolist()
                top_e = torch.topk(e_log, k=min(20, e_log.numel())).indices.tolist()
                best, bs, be = -1e9, None, None
                for si in top_s:
                    for ei in top_e:
                        if ei < si or ei - si + 1 > max_answer_tokens:
                            continue
                        if not (x["allowed"][i, si] and x["allowed"][i, ei]):
                            continue
                        sc = float(s_log[si] + e_log[ei])
                        if sc > best:
                            best, bs, be = sc, si, ei
                if bs is None:
                    continue
                ch = hits[f["hit"]]
                _, offs = th.encode_text(ch["text"], key=ch["chunk_id"])
                ts, te = bs - f["off0"] + f["w0"], be - f["off0"] + f["w0"]
                cs, ce = offs[ts][0], offs[te][1]
                cand = {"hit": f["hit"], "char_s": cs, "char_e": ce, "span": best, "null": null,
                        "rel": float(rel[i])}
                prev = best_per_hit.get(f["hit"])
                if prev is None or cand["span"] - cand["null"] + cand["rel"] > prev["span"] - prev["null"] + prev["rel"]:
                    best_per_hit[f["hit"]] = cand
        return list(best_per_hit.values())

    def answer(self, question: str, history: list[dict] | None = None, top_k: int = 20) -> dict:
        stem, options = parse_multiple_choice(question)
        query = retrieval_query(stem, history)
        if options:
            query = query + " " + " ".join(options.values())
        hits = self.retriever.search(query, top_k=top_k)
        if not hits:
            return {"answer": None, "evidence": NOT_FOUND_MSG, "contexts": [], "confidence": 0.0, "choice": None}
        max_bm25 = max(h["bm25"] for h in hits) or 1.0
        cands = self.read(stem, hits)
        for c in cands:
            ch = hits[c["hit"]]
            c["score"] = (self.w["span"] * (c["span"] - c["null"]) + self.w["rel"] * c["rel"]
                          + self.w["bm25"] * ch["bm25"] / max_bm25)
        cands.sort(key=lambda c: -c["score"])
        if not cands:
            return {"answer": None, "evidence": NOT_FOUND_MSG, "contexts": hits[:3], "confidence": 0.0, "choice": None}
        best = cands[0]
        ch = hits[best["hit"]]
        ans = ch["text"][best["char_s"]:best["char_e"]].strip()
        list_mode = bool(LIST_Q_RE.search(stem))
        evidence = sentence_around(ch["text"], best["char_s"], best["char_e"], list_mode=list_mode)
        conf = 1 / (1 + math.exp(-best["rel"]))
        if best["span"] - best["null"] < self.w["null_margin"] and conf < 0.5:
            conf = min(conf, 0.3)
        choice = None
        if options:
            choice = self._choose_option(options, cands, hits)
        ranked = [hits[c["hit"]] for c in cands[:5]]
        return {"answer": ans, "evidence": evidence, "contexts": ranked, "confidence": conf, "choice": choice,
                "candidates": cands[:5]}

    def _choose_option(self, options: dict, cands: list[dict], hits: list[dict]):
        top = cands[:5]
        scores = np.array([c["score"] for c in top])
        weights = np.exp(scores - scores.max())
        weights /= weights.sum()
        best_letter, best_val = None, -1.0
        for letter, opt in options.items():
            val = 0.0
            for wgt, c in zip(weights, top):
                ch = hits[c["hit"]]
                ans = ch["text"][c["char_s"]:c["char_e"]]
                ev = sentence_around(ch["text"], c["char_s"], c["char_e"])
                val += wgt * (2 * f1_score(opt, ans) + 0.5 * _recall(opt, ev) + 0.2 * _recall(opt, ch["text"]))
            if val > best_val:
                best_letter, best_val = letter, val
        return best_letter, options.get(best_letter)


def _recall(opt: str, text: str) -> float:
    o = set(norm_answer(opt).split())
    return len(o & set(norm_answer(text).split())) / max(len(o), 1)


def format_answer(res: dict) -> str:
    if not res.get("answer"):
        return res.get("evidence") or NOT_FOUND_MSG
    parts = []
    if res.get("choice"):
        letter, text = res["choice"]
        parts.append(f"**Jawaban: {letter}. {text}**")
    else:
        parts.append(f"**{res['answer']}**")
    parts.append(res["evidence"])
    conf = res["confidence"]
    if conf < 0.35:
        parts.append("_(Keyakinan rendah: periksa sumber di bawah.)_")
    if res.get("contexts"):
        parts.append(f"_Sumber: {format_source(res['contexts'][0])}_")
    return "\n\n".join(parts)
