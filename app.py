import logging

import chainlit as cl

import llm
from rag import cited_sources

index = llm.open_index()


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("history", [])
    status = (
        "I'll answer from your course files and show the page for each claim."
        if index.count()
        else "No course files are indexed yet, so I'm answering from general knowledge."
    )
    await cl.Message(
        content=f"Hey! I'm **StudyBuddy** 👋\n\n{status}\n\nWhat are you working on today?"
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    history = cl.user_session.get("history")
    msg = cl.Message(content="")
    await msg.send()

    # Include the previous question so follow-ups like "explain that more" still search well.
    previous = [text for role, text in history if role == "user"][-1:]
    try:
        chunks = await cl.make_async(index.search)("\n".join([*previous, message.content]))
        reply = await cl.make_async(llm.answer)(message.content, chunks, history)
    except Exception:
        logging.exception("Request failed")
        msg.content = "Something went wrong. Check the terminal for details, then try again."
        await msg.update()
        return

    history += [("user", message.content), ("model", reply)]
    sources = cited_sources(reply, chunks)
    if sources:
        reply += "\n\n**Sources**\n" + "\n".join(
            f"- [{n}] {file}, page {page}" for n, file, page in sources
        )
    elif chunks and not llm.is_refusal(reply):
        reply += "\n\n_No source was cited, so check this against your notes._"
    msg.content = reply
    await msg.update()
