"""Quiz logic with no API or UI calls, so it is easy to test."""
import json
import random
import re
from dataclasses import dataclass, replace

LETTERS = "ABCD"

# The shape Gemini must return.
SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "question": {"type": "STRING"},
            "options": {"type": "ARRAY", "items": {"type": "STRING"}},
            "answer": {"type": "STRING", "enum": list(LETTERS)},
            "source": {"type": "INTEGER"},
            "explanation": {"type": "STRING"},
        },
        "required": ["question", "options", "answer", "source", "explanation"],
    },
}


@dataclass(frozen=True)
class Question:
    text: str
    options: tuple[str, ...]
    answer: int  # position of the correct option
    source: int  # 1-based number of the source that proves it
    explanation: str


def parse_quiz(raw: str, source_count: int) -> list[Question]:
    """Keep only well-formed questions. The model's output is never trusted as is."""
    try:
        items = json.loads(raw)
    except (TypeError, ValueError):
        return []
    questions = []
    for item in items if isinstance(items, list) else []:
        try:
            options = tuple(str(option).strip() for option in item["options"])
            question = Question(
                text=str(item["question"]).strip(),
                options=options,
                answer=LETTERS.index(str(item["answer"]).strip().upper()),
                source=int(item["source"]),
                explanation=str(item.get("explanation", "")).strip(),
            )
        except (KeyError, TypeError, ValueError):
            continue
        if (
            question.text
            and len(options) == 4
            and all(options)
            and len(set(options)) == 4
            and 1 <= question.source <= source_count
        ):
            questions.append(question)
    return questions


def shuffled(question: Question, rng=random) -> Question:
    """Models favour some answer positions, so mix the options up."""
    order = list(range(4))
    rng.shuffle(order)
    return replace(
        question,
        options=tuple(question.options[i] for i in order),
        answer=order.index(question.answer),
    )


def read_choice(text: str) -> int | None:
    """'b', 'B)', '(b)' and 'option b' all mean 1. Anything else is None."""
    match = re.fullmatch(r"\s*(?:option\s+)?\(?([a-d])\)?[.)]?\s*", text, re.IGNORECASE)
    return LETTERS.index(match.group(1).upper()) if match else None


def format_question(question: Question, number: int, total: int) -> str:
    options = "\n".join(
        f"- **{letter}.** {option}" for letter, option in zip(LETTERS, question.options)
    )
    return (
        f"**Question {number} of {total}**\n\n{question.text}\n\n{options}\n\n"
        "Reply **A**, **B**, **C** or **D**. Type **stop** to end the quiz."
    )


def feedback(question: Question, choice: int, file: str, page: int) -> str:
    right = f"**{LETTERS[question.answer]}. {question.options[question.answer]}**"
    verdict = "✅ Correct!" if choice == question.answer else f"❌ Not quite. The answer is {right}"
    lines = [verdict, question.explanation, f"_Source: {file}, page {page}_"]
    return "\n\n".join(line for line in lines if line)


def summary(score: int, total: int, missed: list[tuple[str, int]]) -> str:
    text = f"**Quiz finished: {score} out of {total}.**"
    if missed:
        pages = "\n".join(f"- {file}, page {page}" for file, page in dict.fromkeys(missed))
        text += f"\n\nPages to review:\n{pages}"
    return text
