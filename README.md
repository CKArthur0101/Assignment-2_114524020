# Assignment 2 - ReAct Agent (Reasoning & Action Taking)

This repository contains a **single Python-based ReAct agent** for the Assignment 2 requirements:
- one general-purpose agent
- Thought -> Action -> Observation loop
- few-shot prompting
- stop sequence to avoid hallucinated observations
- max iteration limit
- real search API support (Tavily / Serper / DuckDuckGo)
- benchmark mode for the three required tasks

## Repository Structure

- `agent.py` - ReAct agent class
- `tools.py` - search wrapper + small calculator helper
- `main.py` - interactive runner + benchmark mode
- `.env.example` - environment variable template
- `requirements.txt` - dependencies
- `report.pdf` - report draft/template for submission
- `report_source.md` - editable source text used for the report

## Quick Start

### 1) Create and activate a virtual environment

**Windows PowerShell**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python -m venv venv
source venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Create your `.env`
Copy `.env.example` to `.env`, then fill in:
- `OPENAI_API_KEY`
- `OPENAI_BASE_URL` (leave default if using OpenAI)
- `OPENAI_MODEL` (default: `gpt-4o-mini`)
- `SEARCH_PROVIDER` (`tavily`, `serper`, or `ddg`)
- the matching search API key if needed

### 4) Run benchmark mode
This uses the **same ReActAgent instance** for all three required questions.

```bash
python main.py --benchmark
```

Benchmark questions:
1. What fraction of Japan's population is Taiwan's population as of 2025?
2. Compare the main display specs of iPhone 15 and Samsung S24.
3. Who is the CEO of the startup "Morphic" AI search?

### 5) Run one custom question
```bash
python main.py --ask "Who founded Tavily?"
```

## Notes for Submission

1. Run `python main.py --benchmark`
2. Copy the console traces into the report
3. Replace the placeholder trace sections in `report_source.md` / `report.pdf`
4. Push the project to GitHub
5. Submit the GitHub repo link only

## Design Choices

- The agent uses a **few-shot system prompt** because the assignment explicitly requires at least one full Thought / Action / Observation example.
- The LLM call includes a **stop sequence** on `Observation:` so the model cannot fabricate tool output.
- The loop uses a **hard cap** on iterations to avoid infinite loops.
- The same `ReActAgent` object is reused across benchmark tasks, satisfying the assignment constraint.

## Supported Search Providers

### Tavily
Best fit for agent workflows. Returns structured JSON.

### Serper
Google-style search API.

### DuckDuckGo
No key required in many cases. Good fallback for testing.

## Common Commands

```bash
python main.py --benchmark
python main.py --ask "What is the current CEO of OpenAI?"
python main.py --benchmark --save-dir runs
```
