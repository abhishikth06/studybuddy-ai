"""Turn PDFs into searchable chunks that remember their file and page."""
import re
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


def load_pdf(path: Path) -> list[Chunk]:
    """One page at a time, so every chunk has exactly one page to cite."""
    chunks = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = page.extract_text() or ""
        text = text.encode("utf-8", "ignore").decode("utf-8")
        chunks += [Chunk(piece, path.name, number) for piece in chunk_text(text)]
    return chunks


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

    def rebuild(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("No text found. Scanned PDFs need OCR first.")
        # Embed before deleting, so a failed API call keeps the old index.
        vectors = self.embed_documents(chunks)
        collection = self.collection
        self.client.delete_collection(collection.name)
        collection = self.collection
        step = self.client.get_max_batch_size()
        for start in range(0, len(chunks), step):
            batch = chunks[start : start + step]
            collection.add(
                ids=[str(start + i) for i in range(len(batch))],
                embeddings=vectors[start : start + step],
                documents=[c.text for c in batch],
                metadatas=[{"file": c.file, "page": c.page} for c in batch],
            )

    def count(self) -> int:
        return self.collection.count()

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        if not self.count():
            return []
        found = self.collection.query(
            query_embeddings=[self.embed_query(query)],
            n_results=min(k, self.count()),
        )
        return [
            Chunk(text, meta["file"], meta["page"])
            for text, meta in zip(found["documents"][0], found["metadatas"][0])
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
