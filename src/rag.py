import os
import json
import re
from pathlib import Path

import fitz
import numpy as np

from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from openai import OpenAI, RateLimitError, APIError


BOOK_DIR = Path("data/books")
INDEX_DIR = Path("data/index")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def split_text(text, size=900, overlap=140):
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(len(text), start + size)

        if end < len(text):
            boundary = max(
                text.rfind(". ", start, end),
                text.rfind("; ", start, end)
            )

            if boundary > start + size // 2:
                end = boundary + 1

        chunks.append(text[start:end].strip())

        if end == len(text):
            break

        start = max(start + 1, end - overlap)

    return chunks


class BookAssistant:

    def __init__(self):
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL)

        self.chunks = []
        self.embeddings = None
        self.bm25 = None

        self._load()

    def build_index(self):

        BOOK_DIR.mkdir(parents=True, exist_ok=True)

        paths = sorted(BOOK_DIR.glob("*.pdf"))

        if not paths:
            raise RuntimeError(
                "No PDFs found. Add the Fiore textbooks to data/books/."
            )

        chunks = []

        for path in paths:

            with fitz.open(path) as pdf:

                for page_num, page in enumerate(pdf, start=1):

                    for part in split_text(page.get_text()):

                        chunks.append({
                            "document": path.name,
                            "page": page_num,
                            "text": part
                        })

        if not chunks:
            raise RuntimeError(
                "No selectable text found in the PDFs."
            )

        texts = [item["text"] for item in chunks]

        vectors = self.embedder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        INDEX_DIR.mkdir(parents=True, exist_ok=True)

        np.save(
            INDEX_DIR / "embeddings.npy",
            vectors
        )

        (INDEX_DIR / "chunks.json").write_text(
            json.dumps(chunks, indent=2),
            encoding="utf-8"
        )

        self.chunks = chunks
        self.embeddings = np.asarray(vectors)

        self.bm25 = BM25Okapi([
            self._tokens(text)
            for text in texts
        ])

        return len(chunks)

    def _load(self):

        chunks_path = INDEX_DIR / "chunks.json"
        embeddings_path = INDEX_DIR / "embeddings.npy"

        if chunks_path.exists() and embeddings_path.exists():

            self.chunks = json.loads(
                chunks_path.read_text(encoding="utf-8")
            )

            self.embeddings = np.load(embeddings_path)

            self.bm25 = BM25Okapi([
                self._tokens(item["text"])
                for item in self.chunks
            ])

    @staticmethod
    def _tokens(text):

        return re.findall(
            r"[a-zA-Z0-9]+",
            text.lower()
        )

    def retrieve(self, query, improved=True, top_k=5):

        if not self.chunks:
            raise RuntimeError(
                "Index not found. Click Build / refresh index first."
            )

        # Semantic vector search
        query_vector = self.embedder.encode(
            [query],
            normalize_embeddings=True
        )[0]

        similarities = self.embeddings @ query_vector

        vector_order = np.argsort(similarities)[::-1][:30]

        if not improved:

            return [
                (int(i), float(similarities[i]))
                for i in vector_order[:top_k]
            ]

        # BM25 keyword search
        bm25_scores = self.bm25.get_scores(
            self._tokens(query)
        )

        bm25_order = np.argsort(bm25_scores)[::-1][:30]

        # Reciprocal Rank Fusion
        fused = {}

        for rank, idx in enumerate(vector_order):

            fused[int(idx)] = (
                fused.get(int(idx), 0)
                + 1 / (60 + rank + 1)
            )

        for rank, idx in enumerate(bm25_order):

            fused[int(idx)] = (
                fused.get(int(idx), 0)
                + 1 / (60 + rank + 1)
            )

        candidates = sorted(
            fused,
            key=fused.get,
            reverse=True
        )[:15]

        # Cross-encoder reranking
        pairs = [
            (query, self.chunks[idx]["text"])
            for idx in candidates
        ]

        rerank_scores = self.reranker.predict(pairs)

        # Additional query-term relevance scoring
        stopwords = {
            "explain", "describe", "what", "is", "the",
            "a", "an", "of", "and", "with", "for",
            "how", "does", "do", "give", "show",
            "example", "define", "me", "in", "to",
            "on", "by", "from", "this", "that"
        }

        query_terms = set(
            self._tokens(query)
        ) - stopwords

        ranked = []

        for idx, score in zip(candidates, rerank_scores):

            passage_terms = set(
                self._tokens(self.chunks[idx]["text"])
            )

            if query_terms:

                coverage = (
                    len(query_terms.intersection(passage_terms))
                    / len(query_terms)
                )

            else:
                coverage = 0

            # Combine reranker score with keyword coverage
            adjusted_score = (
                float(score) + (1.5 * coverage)
            )

            ranked.append(
                (idx, adjusted_score)
            )

        ranked.sort(
            key=lambda item: item[1],
            reverse=True
        )

        return [
            (int(idx), float(score))
            for idx, score in ranked[:top_k]
        ]

    def _evidence_answer(self, sources, reason):

        if not sources:
            return (
                "**No relevant textbook evidence was retrieved.**\n\n"
                "Try rephrasing your question or checking the indexed PDFs."
            )

        answer = (
            "**Textbook evidence retrieved successfully.**\n\n"
            f"{reason}\n\n"
            "**Relevant passages from the textbooks:**\n\n"
        )

        for number, source in enumerate(sources, start=1):

            answer += (
                f"**[{number}] {source['document']} "
                f"— PDF page {source['page']}**\n\n"
                f"{source['text']}\n\n"
            )

        answer += (
            "---\n"
            "*These are retrieved textbook excerpts, not an "
            "AI-generated explanation. Use the cited evidence "
            "to formulate and verify your answer.*"
        )

        return answer

    def answer(self, query):

        hits = self.retrieve(
            query,
            improved=True,
            top_k=5
        )

        sources = [
            {
                "document": self.chunks[idx]["document"],
                "page": self.chunks[idx]["page"],
                "text": self.chunks[idx]["text"],
                "score": score
            }
            for idx, score in hits
        ]

        context = "\n\n".join(
            f'[{number}] {source["document"]}, '
            f'PDF page {source["page"]}: {source["text"]}'
            for number, source in enumerate(sources, start=1)
        )

        api_key = os.getenv("OPENAI_API_KEY")

        # Offline evidence mode
        if not api_key:

            answer = self._evidence_answer(
                sources,
                "AI answer generation is unavailable because "
                "no OpenAI API key is configured."
            )

            return {
                "answer": answer,
                "sources": sources
            }

        # OpenAI-generated answer mode
        try:

            client = OpenAI(api_key=api_key)

            response = client.chat.completions.create(
                model=os.getenv(
                    "OPENAI_MODEL",
                    "gpt-4o-mini"
                ),
                temperature=0,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an electronics textbook tutor. "
                            "Answer only using the supplied textbook "
                            "excerpts. Cite factual claims using "
                            "[source number]. Include exact document "
                            "titles and PDF page numbers. If evidence "
                            "is insufficient, say so clearly. Never "
                            "invent textbook references. Show calculation "
                            "steps when appropriate."
                        )
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Question: {query}\n\n"
                            f"Textbook evidence:\n{context}"
                        )
                    }
                ]
            )

            answer = response.choices[0].message.content

            if not answer:
                raise RuntimeError(
                    "The AI returned an empty answer."
                )

        except RateLimitError:

            answer = self._evidence_answer(
                sources,
                "AI answer generation is unavailable because "
                "the OpenAI API has insufficient credits or "
                "has reached its usage limit."
            )

        except APIError:

            answer = self._evidence_answer(
                sources,
                "The OpenAI service is unavailable. "
                "You can still use the retrieved textbook evidence."
            )

        except Exception as error:

            answer = self._evidence_answer(
                sources,
                f"AI answer generation could not be completed: {error}"
            )

        return {
            "answer": answer,
            "sources": sources
        }