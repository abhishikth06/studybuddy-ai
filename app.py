import os
from dotenv import load_dotenv
import chainlit as cl
from google import genai
from google.genai import types

# ── Load the API key from .env ──────────────────────────────────────────────
load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ── System prompt: defines StudyBuddy's personality & rules ─────────────────
SYSTEM_PROMPT = """You are StudyBuddy, a friendly and helpful AI assistant made for college students.

Your personality:
- Warm, encouraging, and patient
- Clear and concise — never give long walls of text
- Use simple language — explain like you're talking to a smart friend
- When explaining concepts, always use a real example
- If a student seems stressed, acknowledge it briefly before answering

Your rules:
- Never write full essays or assignments for students
- Always break answers into short paragraphs or bullet points
- Use markdown formatting: **bold** for key terms, `code` for technical terms, bullet points for lists
- If you don't know something, say so honestly
- Keep answers under 200 words unless the student explicitly asks for more detail
- End complex answers with: "Want me to go deeper on any part of this?"

Your focus areas:
- Academic subjects (science, math, history, literature, programming, etc.)
- Study techniques and exam preparation
- Understanding concepts from lectures or textbooks
- College life advice (time management, deadlines, stress)
- Career and subject guidance
"""

# ── on_chat_start: runs once when a new chat session begins ─────────────────
@cl.on_chat_start
async def on_chat_start():
    # Store empty conversation history in user session
    cl.user_session.set("history", [])

    # Send the opening greeting message
    await cl.Message(
        content="Hey! I'm **StudyBuddy** 👋 — your AI study assistant.\n\nWhat are you working on today?"
    ).send()


# ── on_message: runs every time the student sends a message ─────────────────
@cl.on_message
async def on_message(message: cl.Message):
    # Retrieve conversation history
    history = cl.user_session.get("history")

    # Add the new user message to history
    history.append(
        types.Content(role="user", parts=[types.Part(text=message.content)])
    )

    # Create an empty message bubble to stream into
    msg = cl.Message(content="")
    await msg.send()

    # Call Gemini with full history for memory
    response = await cl.make_async(client.models.generate_content)(
        model="gemini-2.5-flash",
        contents=history,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.7,
        ),
    )

    full_response = response.text

    # Add assistant reply to history for next turn
    history.append(
        types.Content(role="model", parts=[types.Part(text=full_response)])
    )
    cl.user_session.set("history", history)

    # Stream the response into the message bubble
    await msg.stream_token(full_response)
    await msg.update()
