"""Turn PDFs into searchable chunks that remember their file and page."""
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import chromadb
from pypdf import PdfReader

COLLECTION = "course_material"


@dataclass(frozen=True)
class Chunk:
    text: str
    file: str
    page: int  # 1-based position in the PDF


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    """Split on word boundaries into overlapping pieces of about `size` characters."""
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end, length = start, 0
        while end < len(words) and (end == start or length + len(words[end]) + 1 <= size):
            length += len(words[end]) + 1
            end += 1
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        # step back far enough to repeat roughly `overlap` characters
        back, kept = end, 0
        while back > start + 1 and kept + len(words[back - 1]) + 1 <= overlap:
            back -= 1
            kept += len(words[back]) + 1
        start = back
    return chunks


def load_pdf(path: Path, name: str | None = None) -> list[Chunk]:
    """One page at a time, so every chunk has exactly one page to cite.

    `name` is the file name to cite when `path` is a temporary upload.
    """
    name = name or path.name
    chunks = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = page.extract_text() or ""
        text = text.encode("utf-8", "ignore").decode("utf-8")
        chunks += [Chunk(piece, name, number) for piece in chunk_text(text)]
    return chunks


def keyword_rank(query: str, texts: list[str], k1: float = 1.5, b: float = 0.75) -> list[int]:
    """BM25: positions of the texts that share words with the query, best first."""
    docs = [Counter(re.findall(r"\w+", text.lower())) for text in texts]
    lengths = [sum(doc.values()) for doc in docs]
    average = (sum(lengths) / len(docs) if docs else 0) or 1
    scores = [0.0] * len(docs)
    for word in set(re.findall(r"\w+", query.lower())):
        containing = sum(1 for doc in docs if word in doc)
        if not containing:
            continue
        rarity = math.log(1 + (len(docs) - containing + 0.5) / (containing + 0.5))
        for i, doc in enumerate(docs):
            count = doc[word]
            if count:
                scores[i] += rarity * count * (k1 + 1) / (
                    count + k1 * (1 - b + b * lengths[i] / average)
                )
    return sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])


class Index:
    """Vector index. `embed_documents` and `embed_query` are passed in so tests need no API."""

    def __init__(self, path: str, embed_documents, embed_query):
        self.embed_documents = embed_documents
        self.embed_query = embed_query
        self.client = chromadb.PersistentClient(path=path)

    @property
    def collection(self):
        # Looked up each time, so a running app sees a re-run of ingest.py.
        return self.client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    def _add(self, collection, chunks: list[Chunk], vectors) -> None:
        step = self.client.get_max_batch_size()
        for start in range(0, len(chunks), step):
            batch = chunks[start : start + step]
            collection.add(
                ids=[f"{c.file}#{start + i}" for i, c in enumerate(batch)],
                embeddings=vectors[start : start + step],
                documents=[c.text for c in batch],
                metadatas=[{"file": c.file, "page": c.page} for c in batch],
            )

    def rebuild(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("No text found. Scanned PDFs need OCR first.")
        # Embed before deleting, so a failed API call keeps the old index.
        vectors = self.embed_documents(chunks)
        self.client.delete_collection(self.collection.name)
        self._add(self.collection, chunks, vectors)

    def add_file(self, chunks: list[Chunk]) -> None:
        """Add one file's chunks, replacing an earlier copy with the same name."""
        if not chunks:
            raise ValueError("No text found. Scanned PDFs need OCR first.")
        vectors = self.embed_documents(chunks)
        collection = self.collection
        collection.delete(where={"file": chunks[0].file})
        self._add(collection, chunks, vectors)

    def count(self) -> int:
        return self.collection.count()

    def search(self, query: str, k: int = 4, mode: str = "hybrid") -> list[Chunk]:
        """`vector` matches by meaning. `hybrid` also matches exact words, such as
        course codes and names, and merges the two rankings."""
        collection = self.collection
        total = collection.count()
        if not total:
            return []
        pool = min(max(k, 20), total)
        found = collection.query(
            query_embeddings=[self.embed_query(query)], n_results=pool
        )
        by_meaning = found["ids"][0]
        chunks = {
            id: Chunk(text, meta["file"], meta["page"])
            for id, text, meta in zip(by_meaning, found["documents"][0], found["metadatas"][0])
        }
        if mode == "vector":
            return [chunks[id] for id in by_meaning[:k]]

        everything = collection.get(include=["documents", "metadatas"])
        by_keyword = []
        for i in keyword_rank(query, everything["documents"])[:pool]:
            id, meta = everything["ids"][i], everything["metadatas"][i]
            by_keyword.append(id)
            chunks.setdefault(id, Chunk(everything["documents"][i], meta["file"], meta["page"]))

        # Reciprocal rank fusion: a chunk scores higher the nearer the top it is in each list.
        scores = Counter()
        for ranking in (by_meaning, by_keyword):
            for rank, id in enumerate(ranking):
                scores[id] += 1 / (60 + rank)
        return [chunks[id] for id in sorted(scores, key=lambda id: -scores[id])[:k]]

    def sample(self, k: int) -> list[Chunk]:
        """Random chunks, for a quiz with no topic."""
        collection = self.collection
        ids = collection.get(include=[])["ids"]
        if not ids:
            return []
        found = collection.get(
            ids=random.sample(ids, min(k, len(ids))), include=["documents", "metadatas"]
        )
        return [
            Chunk(text, meta["file"], meta["page"])
            for text, meta in zip(found["documents"], found["metadatas"])
        ]


def cited_sources(answer: str, chunks: list[Chunk]) -> list[tuple[int, str, int]]:
    """Return (number, file, page) for each valid [n] in the answer. Invented numbers are dropped."""
    numbers = set()
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer):
        numbers.update(int(n) for n in group.split(","))
    return [
        (n, chunks[n - 1].file, chunks[n - 1].page)
        for n in sorted(numbers)
        if 1 <= n <= len(chunks)
    ]
