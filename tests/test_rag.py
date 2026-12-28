import eval as evaluation
import llm
from fpdf import FPDF
from rag import Chunk, Index, chunk_text, cited_sources, load_pdf

WORDS = ["stack", "queue", "graph"]


def vector(text):
    return [float(text.lower().count(w)) + 0.01 for w in WORDS]


def make_pdf(path):
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for word in WORDS:
        pdf.add_page()
        pdf.multi_cell(0, 8, f"This page explains the {word} data structure. " * 5)
    pdf.output(str(path))


def test_chunks_overlap_and_lose_nothing():
    words = [f"w{i}" for i in range(500)]
    chunks = chunk_text(" ".join(words), size=200, overlap=40)
    assert all(len(c) <= 200 for c in chunks)
    assert {w for c in chunks for w in c.split()} == set(words)
    assert chunks[0].split()[-1] in chunks[1].split()


def test_very_long_word_does_not_loop():
    assert chunk_text("a" * 50 + " b", size=10, overlap=5) == ["a" * 50, "b"]


def test_search_returns_the_right_page(tmp_path):
    make_pdf(tmp_path / "notes.pdf")
    index = Index(str(tmp_path / "index"), lambda cs: [vector(c.text) for c in cs], vector)
    index.rebuild(load_pdf(tmp_path / "notes.pdf"))
    top = index.search("what is a queue", k=1)[0]
    assert (top.file, top.page) == ("notes.pdf", 2)


def test_invented_citations_are_dropped():
    chunks = [Chunk("x", "a.pdf", 4), Chunk("y", "a.pdf", 7)]
    assert cited_sources("Yes [2]. No [9]. Both [1, 2].", chunks) == [
        (1, "a.pdf", 4),
        (2, "a.pdf", 7),
    ]


def test_scoring():
    chunks = [Chunk("x", "a.pdf", 4)]
    case = {"file": "a.pdf", "page": 4, "keywords": ["LIFO"]}
    assert all(evaluation.score(case, chunks, "A stack is lifo [1]").values())
    assert evaluation.score({"page": None}, chunks, llm.NOT_FOUND) == {"refused_correctly": True}
