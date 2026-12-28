"""Regression tests for bugs found in review."""
import types

import eval as evaluation
import ingest
import llm
import pytest
from rag import Chunk, Index
from test_rag import make_pdf


def flat_index(path):
    return Index(str(path), lambda cs: [[1.0, 0.5]] * len(cs), lambda q: [1.0, 0.5])


def test_running_app_sees_a_reingest(tmp_path):
    app = flat_index(tmp_path)
    app.rebuild([Chunk("old", "a.pdf", 1)])
    flat_index(tmp_path).rebuild([Chunk("new", "b.pdf", 1)])
    assert [c.file for c in app.search("x")] == ["b.pdf"]


def test_more_chunks_than_one_chroma_batch(tmp_path):
    index = flat_index(tmp_path)
    index.rebuild([Chunk(str(i), "a.pdf", 1) for i in range(6000)])
    assert index.count() == 6000


def test_failed_embedding_keeps_the_old_index(tmp_path):
    index = flat_index(tmp_path)
    index.rebuild([Chunk("old", "a.pdf", 1)])

    def fail(chunks):
        raise RuntimeError("API down")

    index.embed_documents = fail
    with pytest.raises(RuntimeError):
        index.rebuild([Chunk("new", "b.pdf", 1)])
    assert index.count() == 1


def test_ingest_creates_missing_folder(tmp_path):
    with pytest.raises(SystemExit):
        ingest.main(str(tmp_path / "data"))
    assert (tmp_path / "data").is_dir()


def test_one_broken_pdf_does_not_stop_the_rest(tmp_path, monkeypatch):
    (tmp_path / "broken.pdf").write_text("not a pdf")
    make_pdf(tmp_path / "good.pdf")
    index = flat_index(tmp_path / "index")
    monkeypatch.setattr(ingest, "open_index", lambda: index)
    ingest.main(str(tmp_path))
    assert index.count() == 3


def test_refusal_with_curly_apostrophe():
    reply = llm.NOT_FOUND.replace("'", "\u2019")
    assert evaluation.score({"page": None}, [], reply) == {"refused_correctly": True}


def test_history_is_trimmed_and_old_citations_removed(monkeypatch):
    sent = []

    def generate_content(model, contents, config):
        sent.extend(c.parts[0].text for c in contents)
        return types.SimpleNamespace(text="ok")

    models = types.SimpleNamespace(generate_content=generate_content)
    monkeypatch.setattr(llm, "_client", types.SimpleNamespace(models=models))
    history = [("user", "q"), ("model", "A stack is LIFO [1, 2].")] * 30
    llm.answer("next", [], history)
    assert len(sent) == 21
    assert sent[1] == "A stack is LIFO."
