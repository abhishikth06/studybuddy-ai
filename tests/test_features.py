"""Tests for chat upload, quiz mode and hybrid search."""
import json
import random
import types

import llm
import quiz
from google.genai import types as genai_types
from rag import Chunk, Index, keyword_rank, load_pdf
from test_rag import make_pdf


def flat_index(path):
    """Every vector is the same, so meaning search cannot tell chunks apart."""
    return Index(str(path), lambda cs: [[1.0, 0.5]] * len(cs), lambda q: [1.0, 0.5])


# ── hybrid search ───────────────────────────────────────────────────────────
def test_keyword_rank_prefers_rare_exact_words():
    texts = ["the syllabus of the course", "course code CS301 is the DBMS lab", "the exam"]
    assert keyword_rank("what is CS301", texts)[0] == 1
    assert keyword_rank("zebra", texts) == []
    assert keyword_rank("anything", []) == []


def test_hybrid_finds_an_exact_code_that_meaning_search_cannot(tmp_path):
    index = flat_index(tmp_path)
    chunks = [Chunk(f"general notes number {i}", "a.pdf", i) for i in range(1, 30)]
    chunks.append(Chunk("CS301 is the DBMS lab", "a.pdf", 30))
    index.rebuild(chunks)
    # Meaning search sees 30 identical vectors, so its top result is arbitrary.
    # The exact-word match ties with it for first place, so it is always in the top 2.
    assert 30 in [c.page for c in index.search("CS301", k=2, mode="hybrid")]
    assert len(index.search("CS301", k=4, mode="vector")) == 4


def test_hybrid_without_keyword_matches_falls_back_to_meaning(tmp_path):
    index = flat_index(tmp_path)
    index.rebuild([Chunk("alpha", "a.pdf", 1), Chunk("beta", "a.pdf", 2)])
    assert index.search("zebra", k=2) == index.search("zebra", k=2, mode="vector")


# ── upload ──────────────────────────────────────────────────────────────────
def test_uploaded_pdf_is_cited_by_its_real_name(tmp_path):
    make_pdf(tmp_path / "tmp8f3a")  # uploads arrive under a temporary name
    chunks = load_pdf(tmp_path / "tmp8f3a", "notes.pdf")
    assert {c.file for c in chunks} == {"notes.pdf"}


def test_add_file_replaces_same_name_and_keeps_other_files(tmp_path):
    index = flat_index(tmp_path)
    index.rebuild([Chunk("old one", "a.pdf", 1), Chunk("old two", "a.pdf", 2), Chunk("keep", "b.pdf", 1)])
    index.add_file([Chunk("new", "a.pdf", 1)])
    found = {(c.file, c.text) for c in index.search("x", k=10)}
    assert found == {("a.pdf", "new"), ("b.pdf", "keep")}


def test_sample_returns_chunks(tmp_path):
    index = flat_index(tmp_path)
    assert index.sample(3) == []
    index.rebuild([Chunk(str(i), "a.pdf", i) for i in range(1, 6)])
    assert len(index.sample(3)) == 3
    assert len(index.sample(10)) == 5


# ── quiz ────────────────────────────────────────────────────────────────────
GOOD = {"question": "What is LIFO?", "options": ["Stack", "Queue", "Graph", "Tree"],
        "answer": "A", "source": 1, "explanation": "A stack removes the newest item first."}


def test_parse_quiz_keeps_good_and_drops_bad_questions():
    bad = [
        {**GOOD, "options": ["Stack", "Queue"]},           # too few options
        {**GOOD, "options": ["Same", "Same", "X", "Y"]},   # duplicate options
        {**GOOD, "answer": "E"},                           # no such option
        {**GOOD, "source": 9},                             # invented source
        {"question": "No other fields"},
        "not an object",
    ]
    questions = quiz.parse_quiz(json.dumps([GOOD, *bad]), source_count=2)
    assert len(questions) == 1
    assert questions[0].options[questions[0].answer] == "Stack"
    assert quiz.parse_quiz("not json", 2) == []
    assert quiz.parse_quiz('{"question": "an object, not a list"}', 2) == []


def test_shuffle_keeps_the_correct_answer():
    question = quiz.parse_quiz(json.dumps([GOOD]), 1)[0]
    for seed in range(20):
        mixed = quiz.shuffled(question, random.Random(seed))
        assert mixed.options[mixed.answer] == "Stack"
        assert sorted(mixed.options) == sorted(question.options)


def test_read_choice():
    assert [quiz.read_choice(t) for t in ["a", " B ", "c)", "(d)", "Option b", "B."]] == [0, 1, 2, 3, 1, 1]
    assert [quiz.read_choice(t) for t in ["e", "ab", "a stack", "", "what is a queue?"]] == [None] * 5


def test_feedback_and_summary():
    question = quiz.parse_quiz(json.dumps([GOOD]), 1)[0]
    assert "Correct" in quiz.feedback(question, 0, "a.pdf", 3)
    wrong = quiz.feedback(question, 1, "a.pdf", 3)
    assert "A. Stack" in wrong and "a.pdf, page 3" in wrong
    text = quiz.summary(1, 3, [("a.pdf", 3), ("a.pdf", 3), ("b.pdf", 1)])
    assert "1 out of 3" in text and text.count("a.pdf, page 3") == 1
    assert "review" not in quiz.summary(3, 3, [])


def test_make_quiz_sends_a_valid_request_and_limits_the_count(monkeypatch):
    seen = {}

    def generate_content(model, contents, config):
        seen.update(prompt=contents, config=config)
        return types.SimpleNamespace(text=json.dumps([GOOD] * 8))

    models = types.SimpleNamespace(generate_content=generate_content)
    monkeypatch.setattr(llm, "_client", types.SimpleNamespace(models=models))
    questions = llm.make_quiz([Chunk("A stack is LIFO.", "a.pdf", 1)], count=5)
    assert len(questions) == 5
    assert "[1] A stack is LIFO." in seen["prompt"]
    # The SDK checked the schema when the config was built.
    assert isinstance(seen["config"], genai_types.GenerateContentConfig)
    assert seen["config"].response_mime_type == "application/json"
