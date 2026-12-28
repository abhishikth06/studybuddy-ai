"""Score StudyBuddy on your own questions.

Usage: python eval.py [questions.jsonl] [--mode hybrid|vector]
Run it once in each mode to see what hybrid search changes.

Each line: {"question": "...", "file": "syllabus.pdf", "page": 3, "keywords": ["..."]}
For a question your files do NOT answer, use: {"question": "...", "page": null}
"""
import argparse
import json
import os

import llm
from rag import cited_sources


def score(case: dict, chunks, reply: str) -> dict:
    refused = llm.is_refusal(reply)
    if case.get("page") is None:
        return {"refused_correctly": refused}
    expected = (case["file"], case["page"])
    return {
        "retrieved": expected in {(c.file, c.page) for c in chunks},
        "cited": expected in {(f, p) for _, f, p in cited_sources(reply, chunks)},
        "correct": not refused
        and all(k.lower() in reply.lower() for k in case.get("keywords", [])),
    }


def main(path: str = "eval/questions.jsonl", mode: str = llm.SEARCH_MODE) -> None:
    index = llm.open_index()
    if not index.count():
        raise SystemExit("Nothing indexed. Run: python ingest.py")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found. Copy eval/questions.example.jsonl and edit it.")
    with open(path, encoding="utf-8-sig") as handle:
        cases = [json.loads(line) for line in handle if line.strip()]

    totals: dict[str, list[bool]] = {}
    for case in cases:
        chunks = index.search(case["question"], mode=mode)
        result = score(case, chunks, llm.answer(case["question"], chunks, []))
        for name, passed in result.items():
            totals.setdefault(name, []).append(passed)
        failed = [name for name, passed in result.items() if not passed]
        if failed:
            print(f"FAIL {', '.join(failed)}: {case['question']}")

    print(f"\n{len(cases)} questions, {mode} search")
    for name, values in totals.items():
        print(f"{name}: {sum(values)}/{len(values)} ({100 * sum(values) / len(values):.0f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", default="eval/questions.jsonl")
    parser.add_argument("--mode", choices=["hybrid", "vector"], default=llm.SEARCH_MODE)
    arguments = parser.parse_args()
    main(arguments.path, arguments.mode)
