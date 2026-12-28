# 🎓 StudyBuddy AI

StudyBuddy is a sleek, AI-powered college assistant designed to help students master their coursework. Built with **Chainlit** and powered by **Google Gemini**, it provides instant explanations, summarizes topics, and provides career guidance—all within a premium dark-themed interface.

![StudyBuddy UI](https://raw.githubusercontent.com/abhishikth06/studybuddy-ai/master/.github/preview.png) *(Preview placeholder)*

## ✨ Features

- 🔎 **Cited answers**: Answers from your own PDFs, with the file and page.
- 📎 **Upload in chat**: Attach a PDF to a message and ask about it straight away.
- 🧪 **Quiz mode**: Type `/quiz arrays` for questions from your own files, marked with the page.
- 🧭 **Hybrid search**: Matches by meaning and by exact words, such as course codes.
- 📚 **Concept Mastery**: Clear, jargon-free explanations of complex academic topics.
- 📝 **Study Support**: Instant summaries, quiz generation, and lecture breakdown.
- 🎓 **Campus Life**: Advice on time management, productivity, and stress handling.
- 🧠 **Context Awareness**: Remembers the entire conversation flow for natural follow-up questions.
- 🎨 **Premium UI**: Custom dark-mode interface with purple glow aesthetics.

## 🛠️ Tech Stack

- **Logic**: Python 3.10+
- **LLM**: Google Gemini API
- **UI Framework**: Chainlit
- **Environment**: python-dotenv

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/abhishikth06/studybuddy-ai.git
cd studybuddy-ai
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Setup Environment
Create a `.env` file in the root directory and add your Gemini API Key:
```env
GEMINI_API_KEY=your_api_key_here
```
> Get your free key at [aistudio.google.com](https://aistudio.google.com)

### 4. Add your course files
Put PDFs in `data/`, then run:
```bash
python ingest.py
```
The text is sent to the Gemini API to be indexed.
You can also attach a PDF in the chat. It is saved to `data/` and shared with everyone using the same app.

### 5. Launch StudyBuddy
```bash
chainlit run app.py -w
```

## 📊 Measure accuracy
Copy `eval/questions.example.jsonl` to `eval/questions.jsonl`, write your own questions, then run `python eval.py`.
Compare search methods with `python eval.py --mode vector` and `python eval.py --mode hybrid`.
Run the tests with `pip install -r requirements-dev.txt` and `python -m pytest`.

## 📖 Usage Examples

- *"Explain quantum entanglement using a soccer analogy."*
- *"I have a history exam on the Industrial Revolution. Give me a 5-point summary."*
- *"How should I prioritize my tasks if I have three deadlines on Friday?"*

## 📜 License
Distributed under the MIT License. See `LICENSE` for more information.

---
*Built with ❤️ for students, by students.*
