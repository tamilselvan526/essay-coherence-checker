<div align="center">

# 🧠 Coherence Craft
### *AI-Powered Essay Coherence Analysis*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.20%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-a78bfa?logo=opensourceinitiative&logoColor=white)](LICENSE)
[![NLP](https://img.shields.io/badge/NLP-BERT%20%7C%20TF--IDF-6366f1)](https://huggingface.co/sentence-transformers)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=github-actions&logoColor=white)](.github/workflows/ci.yml)

*Evaluate the logical flow of ideas between sentences — powered by BERT semantic embeddings and cosine similarity.*

[Getting Started](#-installation) · [Usage](#-usage) · [Features](#-features) · [Architecture](#-architecture)

</div>

---

## ✨ Features

| Feature | Description |
|---|---|
| 🤖 **BERT Embeddings** | Semantic sentence-level embeddings via `sentence-transformers` (`all-MiniLM-L6-v2`) |
| 📊 **TF-IDF Mode** | Lightweight keyword-frequency analysis (no GPU needed) |
| 🎯 **Coherence Scoring** | Length-weighted cosine similarity, normalized to a 0–100 score |
| ⚠️ **Low Coherence Flags** | Configurable threshold to detect abrupt topic shifts |
| 🖥️ **Beautiful Web UI** | Dark-themed Streamlit dashboard with sidebar, charts, and file upload |
| ⌨️ **Full CLI** | File or stdin input, colour-coded terminal output, and a `--verbose` debug mode |
| 📥 **File Upload** | Upload `.txt` / `.md` documents in the web UI for instant analysis |
| 📈 **Flow Chart** | Interactive line chart visualizing similarity scores sentence-by-sentence |
| 💾 **Downloadable Report** | One-click export of a detailed plain-text analysis report |
| ✅ **CI/CD** | Automated test + lint runs via GitHub Actions |

---

## 🖼️ Screenshot

```
=============================================
        SENTENCE-LEVEL COHERENCE ANALYSIS
=============================================
 1. Students need good study habits to perform well in exams.
    Similarity with previous: N/A (first sentence)
---------------------------------------------
 2. Reading notes every day helps improve memory and understanding.
    Similarity with previous: 0.5382
---------------------------------------------
 3. The city has many beautiful parks and shopping malls.
    Similarity with previous: 0.0831  [LOW COHERENCE]
---------------------------------------------
 4. Regular revision also reduces stress before tests.
    Similarity with previous: -0.1103 [LOW COHERENCE]
---------------------------------------------
 5. Discussing topics with friends can make learning more effective.
    Similarity with previous: 0.1868  [LOW COHERENCE]
---------------------------------------------

=============================================
                 OVERALL RESULT
=============================================
Average Similarity:               0.1876
Coherence Score:                  59/100
Transitions at/above threshold:   25.0% (Threshold: 0.3)
=============================================
```

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     Coherence Craft                          │
├───────────────────────┬──────────────────────────────────────┤
│   CLI (main.py)       │   Web UI (ui.py · Streamlit)         │
│   ├── argparse args   │   ├── Sidebar config (method/thresh) │
│   ├── file / stdin    │   ├── Text editor + File uploader    │
│   └── colored output  │   ├── Line chart visualization       │
│                       │   └── Downloadable text report       │
├───────────────────────┴──────────────────────────────────────┤
│                      utils.py (core NLP)                     │
│   ┌──────────────┐  ┌──────────────┐  ┌───────────────────┐ │
│   │ Sentence     │  │ Embedding    │  │ Coherence         │ │
│   │ Splitting    │  │ Generation   │  │ Evaluation        │ │
│   │ spaCy/NLTK   │  │ BERT / TF-IDF│  │ cosine similarity │ │
│   └──────────────┘  └──────────────┘  └───────────────────┘ │
├──────────────────────────────────────────────────────────────┤
│  config.py  ─  Central defaults (threshold, model, paths)   │
└──────────────────────────────────────────────────────────────┘
```

---

## 📦 Project Structure

```
📁 essay-coherence-checker/
├── 🐍 main.py              CLI entrypoint with colored output
├── 🎨 ui.py                Streamlit web dashboard
├── ⚙️  utils.py             Core NLP utility functions
├── 🔧 config.py            Centralized configuration
├── 📋 requirements.txt     Dependency manifest
├── 📝 sample_input.txt     Example text file for testing
├── 📁 tests/
│   ├── test_utils.py       Unit tests for NLP functions
│   └── test_main.py        CLI integration tests
├── 📁 .github/
│   └── workflows/ci.yml    GitHub Actions pipeline
├── 📄 LICENSE              MIT License
└── 📄 README.md            This file
```

---

## 🚀 Installation

> **Recommended:** Use the project virtual environment (`.venv`) to avoid torch DLL conflicts.

### 1. Clone the repository

```bash
git clone https://github.com/tamilselvan526/essay-coherence-checker.git
cd essay-coherence-checker
```

### 2. Create & activate a virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Download spaCy model for better sentence splitting

```bash
python -m spacy download en_core_web_sm
```

---

## 💻 Usage

### Web UI (recommended)

```bash
streamlit run ui.py
```

Then open `http://localhost:8501` in your browser.

---

### CLI

#### Paste text interactively

```bash
python main.py
```

#### Analyze a file

```bash
python main.py --file sample_input.txt
```

#### All options

```bash
python main.py --file essay.txt --method bert --threshold 0.3 --output report.txt --verbose
```

| Argument | Default | Description |
|---|---|---|
| `--file` | *(stdin)* | Path to a `.txt` input file |
| `--method` | `bert` | Embedding method: `bert` or `tfidf` |
| `--threshold` | `0.3` | Low-coherence detection boundary |
| `--output` | `output.txt` | Report file save path |
| `--verbose` | `False` | Show detailed internal logging |

---

## 🧪 Running Tests

```bash
# Install test dependencies if needed
pip install pytest ruff

# Run all unit tests
pytest

# Lint check
ruff check .
```

---

## 🔬 How It Works

1. **Sentence Splitting** — Text is segmented using `spaCy` (preferred) with a `NLTK` fallback and a final regex safety net.
2. **Embedding Generation** — Each sentence is converted to a dense vector:
   - **BERT mode:** `all-MiniLM-L6-v2` via `sentence-transformers` (semantic, context-aware)
   - **TF-IDF mode:** Bag-of-words matrix via `scikit-learn` (lightweight, keyword-based)
3. **Cosine Similarity** — Adjacent sentence pairs are compared using cosine similarity (`[-1, 1]`).
4. **Coherence Score** — A length-weighted average of similarities is mapped to a `[0, 100]` score.
5. **Threshold Flagging** — Transitions below the set threshold are marked as **LOW COHERENCE**.

---

## 🤝 Contributing

Contributions are welcome! Please open an issue to discuss changes before submitting a PR.

---

## 📄 License

Distributed under the [MIT License](LICENSE).

---

<div align="center">
Made with ❤️ using Python · spaCy · Sentence-Transformers · Streamlit
</div>
