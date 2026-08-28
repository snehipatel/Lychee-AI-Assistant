# Lychee — AI Desktop Automation Assistant

Lychee is a desktop automation assistant that translates natural language commands into Windows UI Automation actions. Built as a solo project.

## What it does

Type a command like `"open chrome and go to youtube.com"` and Lychee will:
1. Parse it into a sequence of intents
2. Execute each via Windows UIA (open Chrome, navigate to the URL)
3. Verify each action succeeded
4. Log everything to SQLite for later analysis
5. Mine action patterns to discover reusable macros

## Quick Start

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run Desktop Assistant (Voice + Companion Overlay)
python main.py

# Run in Text Mode
python main.py --text

# Launch Analytics Dashboard
streamlit run dashboard/app.py
```

## Project Structure

```
lychee/
├── core/          # Pipeline orchestrator & conversational AI
├── input/         # Speech recognition (Groq Whisper / Vosk) & text input
├── parser/        # Intent parsing (Rule-based, ML classifier, LLM planner)
├── executor/      # Windows UIA desktop executor
├── verifier/      # UI state verification & retry loop
├── security/      # Content-scoped action sandbox
├── logger/        # SQLite action & failure logging
├── mining/        # Pattern mining (FP-Growth via mlxtend)
├── ui/            # Floating mascot companion with radial equalizer
└── config.py      # Central configuration

dashboard/         # Streamlit analytics dashboard (3 views)
notebooks/         # Pattern mining analysis Jupyter notebook
tests/             # Unit and integration test suite
```

## Current Status

✅ Complete (Phases 1–6): UIA Automation, Hybrid Parsing, Voice Engine, UI Mascot, Verification Loop, Security Sandbox, Pattern Mining, and Streamlit Dashboard.

## Tech Stack

- **Language**: Python 3.11+
- **UIA**: pywinauto + uiautomation
- **Speech**: Groq Whisper STT + pyttsx3 SAPI5 TTS
- **Reasoning**: Groq LLM (Llama-3.3-70B / GPT-OSS-120B)
- **UI Mascot**: Tkinter (Alpha-transparent canvas with harmonic radial animation)
- **Database**: SQLite (WAL mode)
- **Mining**: mlxtend (FP-Growth + Association Rules)
- **Dashboard**: Streamlit
- **Testing**: pytest (125 tests)
