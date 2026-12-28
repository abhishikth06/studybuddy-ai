import logging
import os
import shutil
from pathlib import Path

import chainlit as cl

import llm
import quiz
from rag import cited_sources, load_pdf

DATA = Path("data")
MAX_UPLOAD_CHUNKS = int(os.getenv("MAX_UPLOAD_CHUNKS", "1000"))  # roughly 300 pages
QUIZ_SOURCES = 6

index = llm.open_index()


async def say(content: str) -> None:
    await cl.Message(content=content).send()


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("history", [])
    status = (
        "I'll answer from your course files and show the page for each claim."
        if index.count()
        else "No course files are indexed yet, so I'm answering from general knowledge."
    )
    await say(
        f"Hey! I'm **StudyBuddy** 👋\n\n{status}\n\n"
        "- 📎 Attach a PDF to add your own notes\n"
        "- 🧪 Type `/quiz` or `/quiz your topic` to test yourself\n\n"
        "What are you working on today?"
    )


@cl.on_message
async def on_message(message: cl.Message):
    try:
        await handle(message)
    except Exception:
        logging.exception("Request failed")
        await say("Something went wrong. Check the terminal for details, then try again.")


async def handle(message: cl.Message) -> None:
    if message.elements:
        await say("\n".join(await add_uploads(message.elements)))
    text = message.content.strip()
    if not text:
        return
    if cl.user_session.get("quiz"):
        await quiz_turn(text)
    elif text.lower() == "/quiz" or text.lower().startswith("/quiz "):
        await start_quiz(text[5:].strip())
    else:
        await answer(text)


async def add_uploads(elements) -> list[str]:
    """Index each attached PDF and keep a copy in data/ so `ingest.py` still includes it."""
    lines = []
    for element in elements:
        name = Path(element.name or "file").name  # drops any folder parts
        if not element.path or not name.lower().endswith(".pdf"):
            lines.append(f"- {name}: skipped, only PDF files are supported")
            continue
        try:
            chunks = await cl.make_async(load_pdf)(Path(element.path), name)
        except Exception:
            lines.append(f"- {name}: skipped, the PDF could not be read")
            continue
        if not chunks:
            lines.append(f"- {name}: skipped, no text found (is it a scan?)")
        elif len(chunks) > MAX_UPLOAD_CHUNKS:
            lines.append(f"- {name}: skipped, too large. Split it into smaller files")
        else:
            try:
                await cl.make_async(index.add_file)(chunks)
            except Exception:
                logging.exception("Could not index %s", name)
                lines.append(f"- {name}: could not be indexed. Check the terminal for details")
                continue
            DATA.mkdir(exist_ok=True)
            shutil.copyfile(element.path, DATA / name)
            pages = len({chunk.page for chunk in chunks})
            lines.append(f"- **{name}**: added ({pages} pages with text). Ask me about it!")
    return lines


async def answer(text: str) -> None:
    history = cl.user_session.get("history")
    msg = cl.Message(content="")
    await msg.send()

    # Include the previous question so follow-ups like "explain that more" still search well.
    previous = [content for role, content in history if role == "user"][-1:]
    query = "\n".join([*previous, text])
    chunks = await cl.make_async(index.search)(query, mode=llm.SEARCH_MODE)
    reply = await cl.make_async(llm.answer)(text, chunks, history)

    history += [("user", text), ("model", reply)]
    sources = cited_sources(reply, chunks)
    if sources:
        reply += "\n\n**Sources**\n" + "\n".join(
            f"- [{n}] {file}, page {page}" for n, file, page in sources
        )
    elif chunks and not llm.is_refusal(reply):
        reply += "\n\n_No source was cited, so check this against your notes._"
    msg.content = reply
    await msg.update()


async def start_quiz(topic: str) -> None:
    if not index.count():
        await say("Attach a PDF first, then I can quiz you on it.")
        return
    if topic:
        chunks = await cl.make_async(index.search)(topic, QUIZ_SOURCES, llm.SEARCH_MODE)
    else:
        chunks = await cl.make_async(index.sample)(QUIZ_SOURCES)
    questions = await cl.make_async(llm.make_quiz)(chunks)
    if not questions:
        await say("I couldn't write a quiz from that. Try another topic.")
        return
    cl.user_session.set(
        "quiz", {"questions": questions, "chunks": chunks, "at": 0, "score": 0, "missed": []}
    )
    await say(quiz.format_question(questions[0], 1, len(questions)))


async def quiz_turn(text: str) -> None:
    state = cl.user_session.get("quiz")
    questions, at = state["questions"], state["at"]
    if text.lower() in ("stop", "/stop"):
        cl.user_session.set("quiz", None)
        await say(quiz.summary(state["score"], at, state["missed"]).replace("finished", "stopped"))
        return
    choice = quiz.read_choice(text)
    if choice is None:
        await say("Reply **A**, **B**, **C** or **D**, or type **stop** to end the quiz.")
        return

    question = questions[at]
    source = state["chunks"][question.source - 1]
    if choice == question.answer:
        state["score"] += 1
    else:
        state["missed"].append((source.file, source.page))
    state["at"] = at = at + 1

    reply = quiz.feedback(question, choice, source.file, source.page) + "\n\n---\n\n"
    if at < len(questions):
        reply += quiz.format_question(questions[at], at + 1, len(questions))
    else:
        cl.user_session.set("quiz", None)
        reply += quiz.summary(state["score"], len(questions), state["missed"])
    await say(reply)
