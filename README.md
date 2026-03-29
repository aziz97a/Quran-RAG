# Muslim GPT 🕌

A local RAG (Retrieval-Augmented Generation) assistant specialising in Islamic texts, combined with an optional voice-based ChatGPT interface.

## Features

- **PDF Indexing** (`muslim.py`): Extracts text from Arabic PDFs via OCR (Tesseract), generates semantic embeddings with [INSTRUCTOR](https://github.com/HKUNLP/instructor-embedding), and builds a FAISS vector index.
- **Query & Answer** (`query_and_answer.py`): Accepts Arabic or English questions, retrieves the top-k relevant chunks from the FAISS index, and answers using a local LLM via [Ollama](https://ollama.com/).
- **Voice Assistant** (`main.py`): Records microphone input, transcribes with OpenAI Whisper, gets a response from ChatGPT, and speaks it back using OpenAI TTS (streaming PCM).

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.10+ | Tested on 3.10/3.11 |
| [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) | Install with Arabic language pack (`ara`) |
| [Ollama](https://ollama.com/) | For local LLM inference in `query_and_answer.py` |
| NVIDIA GPU (optional) | Speeds up embedding generation; CPU works too |
| OpenAI API key | Required only for `main.py` (voice assistant) |

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/muslim-gpt.git
cd muslim-gpt

# 2. Create a virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS/Linux

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Install PyTorch separately (pick the right CUDA version)
# https://pytorch.org/get-started/locally/
# Example (CUDA 11.8):
# pip install torch --index-url https://download.pytorch.org/whl/cu118
```

---

## Configuration

Create a `.env` file in the project root (for the voice assistant):

```env
OPENAI_API_KEY=sk-...
```

> **Note:** `.env` is listed in `.gitignore` and will never be committed.

---

## Usage

### 1. Build the FAISS Index

Place your Arabic PDF in the project folder and run:

```bash
python muslim.py
```

This produces `index.faiss` and `text_chunks.npy` (excluded from Git — rebuild locally).

### 2. Ask Questions

```bash
python query_and_answer.py
```

Modify the `user_query` variable inside the script, or wrap it in a CLI/web interface of your choice.

### 3. Voice Assistant

```bash
python main.py
```

- Press **Enter** to start recording (5 seconds by default).
- Type your message and press **Enter** to chat via text.
- Type **çıkış** to exit.

---

## Project Structure

```
muslim-gpt/
├── main.py               # Voice assistant (OpenAI Whisper + TTS + ChatGPT)
├── muslim.py             # PDF → FAISS index builder
├── query_and_answer.py   # FAISS retrieval + Ollama LLM answering
├── instruction.txt       # Embedding instruction prompt (auto-generated)
├── requirements.txt      # Python dependencies
└── .env                  # API keys (NOT committed)
```

> **Large files not included in the repository:**
> `index.faiss`, `text_chunks.npy`, and PDF source books must be generated/provided locally.

---

## Contributing

Pull requests are welcome. For major changes please open an issue first to discuss what you'd like to change.

## License

[MIT](LICENSE)
