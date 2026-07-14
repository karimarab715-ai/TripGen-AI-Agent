# TripGen AI Agent

An AI agent that automates trip generation calculations for Transportation
Impact Studies (TIS), using Retrieval-Augmented Generation over the ITE Trip
Generation Manual and a deterministic Python calculation engine.

## Status

🚧 Under active, step-by-step development. Current module: `agent/state.py`
(the typed state schema shared across the whole pipeline).

## Local setup

### 1. Create and activate a virtual environment

macOS/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

Windows (PowerShell):
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

In VS Code, once the venv is created, open the Command Palette
(`Cmd/Ctrl+Shift+P`) → **Python: Select Interpreter** → choose the one at
`./venv/bin/python` (or `.\venv\Scripts\python.exe` on Windows) so the editor
and terminal use the same environment.

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Then edit `.env` and add your `OPENAI_API_KEY`.

## Project structure

```
TripGen-AI/
├── agent/          # LangGraph state schema and graph orchestration
├── tools/          # Excel Reader, Manual Search, Validator, Calculator, P/A Calculator, Report Generator
├── rag/            # PDF loading, chunking, embeddings, vector store
├── documents/      # ITE Manual PDF goes here (not committed to git)
├── uploads/        # User-uploaded project Excel files (not committed to git)
├── outputs/        # Generated reports (not committed to git)
├── config/         # P/A split rules, unit conversion tables, model settings
├── templates/      # Excel report templates
└── tests/          # Unit tests, especially for the calculation engine
```

## Design principle

The LLM only ever reasons, retrieves, and interprets. All numeric
engineering calculations (unit conversion, trip generation equations, peak
hour math, production/attraction splits) happen exclusively in Python, in
`tools/`. This is enforced at the data layer (see `agent/state.py`), not
just by convention.
