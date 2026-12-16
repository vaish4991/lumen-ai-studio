# LUMEN — AI Knowledge Intelligence Studio

> *"Less time consuming information. More time understanding it."*

LUMEN is a full-stack AI-powered knowledge-processing workspace built with Python, FastAPI, SQLAlchemy, and modern web technologies. It transforms YouTube videos, academic research papers (PDF/DOCX/TXT), and technical images into structured summaries, evidence-grounded insights, RAG-powered conversations, interactive study materials, and exportable reports.

## Key Features

- **YouTube Video Intelligence**: URL validation, accessible transcript extraction with timestamps, 30s / 2m / detailed / beginner summaries, highlight cards with jump links, chapter detection, multilingual translation (English, Hindi, Marathi), and timestamp-grounded Video Chatbot.
- **Research Paper Intelligence**: Drag-and-drop PDF/DOCX/TXT upload with PyMuPDF + pdfplumber + OCR fallback, 15-section page-grounded analysis, Beginner Mode, Research Gap Finder, Cross-Document Intelligence, and RAG Research Chatbot with `[Page X]` citations.
- **Image Intelligence**: OCR (`pytesseract`) + multimodal AI Vision to decode diagrams, charts, equations, and handwritten notes.
- **LUMEN AI Assistant**: Persistent conversational workspace supporting General, Video, Research, Image, and Multi-Document RAG contexts.
- **Smart Study Workspace**: Smart Notes, 3D interactive Flashcards, difficulty-tuned Quizzes with grading, and Revision Mode sheets.
- **Knowledge Library & Exports**: Search, filter, tags, folders, favorites, interactive Concept Knowledge Graph, and one-click branded PDF, CSV, TXT, and DOCX exports.

## Tech Stack

- **Backend**: Python 3.11+, FastAPI, Uvicorn, SQLAlchemy, Pydantic, SQLite (PostgreSQL-ready)
- **AI & RAG**: Gemini API (`google-genai`, primary), OpenAI API (`openai`, optional), vector chunking & cosine-similarity retrieval
- **Media & Docs**: `youtube-transcript-api`, `yt-dlp`, `PyMuPDF`, `pdfplumber`, `python-docx`, `Pillow`, `pytesseract`, `fpdf2`
- **Frontend**: HTML5, Custom CSS3 Design System, Jinja2, JavaScript, Lucide Icons, Chart.js, Marked.js

## Setup & Local Installation

1. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your `GEMINI_API_KEY` (or `OPENAI_API_KEY` and set `AI_PROVIDER=openai`).

   *(Optional)* For scanned PDF/image OCR via Tesseract, install Tesseract on macOS with `brew install tesseract`.

4. **Initialize the database & run the application**:
   The SQLite database (`lumen.db`) initializes automatically on startup.
   ```bash
   uvicorn app.main:app --reload
   ```
   Or:
   ```bash
   python run.py
   ```
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Running Tests

```bash
pytest -v
```
