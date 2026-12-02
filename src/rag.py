import os, json, re
from pathlib import Path
import fitz
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from openai import OpenAI

BOOK_DIR = Path("data/books")
INDEX_DIR = Path("data/index")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

def split_text(text, size=900, overlap=140):
    text = re.sub(r"\s+", " ", text).strip()
    if not text: return []
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            boundary = max(text.rfind(". ", start, end), text.rfind("; ", start, end))
            if boundary > start + size // 2: end = boundary + 1
        chunks.append(text[start:end].strip())
        if end == len(text): break
        start = max(start + 1, end - overlap)
    return chunks

class BookAssistant:
    def __init__(self):
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL)
        self.chunks, self.embeddings, self.bm25 = [], None, None
        self._load()

    def build_index(self):
        BOOK_DIR.mkdir(parents=True, exist_ok=True)
        paths = sorted(BOOK_DIR.glob("*.pdf"))
        if not paths: raise RuntimeError("No PDFs found. Add the Fiore textbooks to data/books/ and retry.")
        chunks = []
        for path in paths:
            pdf = fitz.open(path)
            for page_num, page in enumerate(pdf, start=1):
                for part in split_text(page.get_text()):
                    chunks.append({"document": path.name, "page": page_num, "text": part})
        if not chunks: raise RuntimeError("No selectable text found in the PDFs.")
        texts = [x["text"] for x in chunks]
        vectors = self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        np.save(INDEX_DIR / "embeddings.npy", vectors)
        (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, indent=2), encoding="utf-8")
        self.chunks, self.embeddings = chunks, np.asarray(vectors)
        self.bm25 = BM25Okapi([self._tokens(t) for t in texts])
        return len(chunks)

    def _load(self):
        cp, ep = INDEX_DIR / "chunks.json", INDEX_DIR / "embeddings.npy"
        if cp.exists() and ep.exists():
            self.chunks = json.loads(cp.read_text(encoding="utf-8"))
            self.embeddings = np.load(ep)
            self.bm25 = BM25Okapi([self._tokens(x["text"]) for x in self.chunks])

    @staticmethod
    def _tokens(text):
        return re.findall(r"[a-zA-Z0-9]+", text.lower())

    def retrieve(self, query, improved=True, top_k=5):
        if not self.chunks: raise RuntimeError("Index not found. Click Build / refresh index in the sidebar first.")
        qv = self.embedder.encode([query], normalize_embeddings=True)[0]
        sims = self.embeddings @ qv
        vector_order = np.argsort(sims)[::-1][:30]
        if not improved:
            return [(int(i), float(sims[i])) for i in vector_order[:top_k]]
        bm_scores = self.bm25.get_scores(self._tokens(query))
        bm_order = np.argsort(bm_scores)[::-1][:30]
        # Reciprocal-rank fusion over vector and BM25 candidate lists.
        fused = {}
        for rank, idx in enumerate(vector_order): fused[int(idx)] = fused.get(int(idx), 0) + 1/(60+rank+1)
        for rank, idx in enumerate(bm_order): fused[int(idx)] = fused.get(int(idx), 0) + 1/(60+rank+1)
        candidates = sorted(fused, key=fused.get, reverse=True)[:15]
        pairs = [(query, self.chunks[i]["text"]) for i in candidates]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)[:top_k]
        return [(int(i), float(s)) for i,s in ranked]

    def answer(self, query):
        hits = self.retrieve(query, improved=True, top_k=5)
        sources = [{"document": self.chunks[i]["document"], "page": self.chunks[i]["page"],
                    "text": self.chunks[i]["text"], "score": score} for i,score in hits]
        context = "\n\n".join(f'[{n}] {s["document"]}, PDF page {s["page"]}: {s["text"]}' for n,s in enumerate(sources,1))
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            answer = ("**Relevant textbook passages retrieved.** Add `OPENAI_API_KEY` to enable a generated answer.\n\n"
                      "Review the cited passages below and formulate your answer from this evidence.")
        else:
            client = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                temperature=0,
                messages=[
                    {"role":"system","content":"You are an electronics textbook tutor. Answer ONLY from the supplied textbook excerpts. Cite every factual claim using [source number] and include the exact document title and PDF page. If evidence is insufficient, clearly say the answer was not found in the indexed textbooks. Do not invent page references. For calculations, show steps and distinguish textbook formulas from computed values."},
                    {"role":"user","content":f"Question: {query}\n\nTextbook evidence:\n{context}"}
                ])
            answer = response.choices[0].message.content
        return {"answer":answer, "sources":sources}
