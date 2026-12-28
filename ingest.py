"""Index every PDF in data/.  Usage: python ingest.py"""
from pathlib import Path

from llm import open_index
from rag import load_pdf


def main(folder: str = "data") -> None:
    Path(folder).mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() == ".pdf")
    if not files:
        raise SystemExit(f"Put your syllabus PDFs in {folder}/ first.")
    chunks = []
    for path in files:
        try:
            found = load_pdf(path)
        except Exception as error:
            print(f"{path.name}: skipped, could not read it ({error})")
            continue
        print(f"{path.name}: {len(found)} chunks" + ("" if found else " (no text, scanned PDF?)"))
        chunks += found
    open_index().rebuild(chunks)
    print(f"Indexed {len(chunks)} chunks.")


if __name__ == "__main__":
    main()
