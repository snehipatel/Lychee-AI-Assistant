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

# Run
python main.py
```

## Project Structure

```
lychee/
├── core/          # Pipeline orchestrator
├── input/         # Text input (MVP), voice input (stretch)
├── parser/        # Intent parsing (rule-based MVP, ML stretch)
├── executor/      # Windows UIA executor
├── verifier/      # Action verification
├── logger/        # SQLite action logging
├── mining/        # Pattern mining (Apriori/FP-Growth)
└── config.py      # Central configuration

dashboard/         # Streamlit dashboard
tests/             # Unit and integration tests
```

## Current Status

🔧 Phase 1: Building UIA Executor

## Tech Stack

- **Language**: Python 3.11+
- **UIA**: pywinauto + uiautomation
- **Database**: SQLite
- **Mining**: mlxtend
- **Dashboard**: Streamlit
