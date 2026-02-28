# File System Assignment (Python CLI + Gemini)

This project implements a menu-driven CLI app:

- `fs_tools.py`: core file system tools (read/list/write/search)
- `llm_file_assistant.py`: interactive CLI + Gemini tool-calling assistant

## Features

### Part A: Core File System Tools

- `read_file(filepath: str) -> dict`
  - Supports `.txt`, `.pdf`, `.docx`
  - Returns content + metadata
  - Graceful error handling

- `list_files(directory: str, extension: str | None = None) -> list`
  - Lists files in a directory
  - Optional extension filtering (`.pdf`, `.txt`, `.docx`)
  - Returns metadata (name, path, size, modified)

- `write_file(filepath: str, content: str) -> dict`
  - Writes text content
  - Creates parent directories automatically
  - Returns success/failure and bytes written

- `search_in_file(filepath: str, keyword: str) -> dict`
  - Case-insensitive search
  - Returns matches with surrounding context

### Part B: LLM Integration

- Gemini tool/function calling
- Automatic tool dispatch based on natural language
- Supports queries like:
  - "Read all resumes in the resumes folder"
  - "Find resumes mentioning Python experience"
  - "Create a summary file for resume_john_doe.pdf"

## Setup

1. Create virtual env and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Configure environment variables:

```bash
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env`.
Optional: set `GEMINI_MODEL` (default is `gemini-3-flash-preview`).

## Run CLI App

```bash
python3 llm_file_assistant.py
```

You will see menu options:

1. List files
2. Read a file
3. Search keyword in file
4. Write a file
5. Ask Gemini (tool-calling)
0. Exit

When a tool runs, the app logs:

- `[tool call started] ...`
- `[tool call completed] ...`
- `[tool call failed] ...` (if any error)

## Sample Data

Put your dummy resume files under:

- `sample_data/`

You can mix `.txt`, `.pdf`, `.docx`.

## Example Prompts

- `Read all resumes in sample_data`
- `List only .txt files in sample_data`
- `Find resumes mentioning Python in sample_data`
- `Create a summary file at output/summary_john.txt for sample_data/resume_john_doe.txt`

## Optional Tests

```bash
pytest -q
```

## Notes

- `llm_file_assistant.py` constrains file operations to the project workspace root.
- Paths in prompts can be relative (recommended), such as `sample_data/resume_1.txt`.
- If configured model is unavailable, the app auto-falls back to an available Gemini model.
- Python `3.11+` is recommended to avoid old-runtime warnings from `google-auth` and SSL libs.

## Requirement Check

Assignment requirements are satisfied as follows:

- Part A
  - `read_file(filepath: str) -> dict`: implemented in `fs_tools.py`, supports TXT/PDF/DOCX, returns content + metadata, graceful errors.
  - `list_files(directory: str, extension: str = None) -> list`: implemented in `fs_tools.py`, supports extension filtering + metadata.
  - `write_file(filepath: str, content: str) -> dict`: implemented in `fs_tools.py`, creates missing directories.
  - `search_in_file(filepath: str, keyword: str) -> dict`: implemented in `fs_tools.py`, case-insensitive with context snippets.
- Part B
  - Gemini integration implemented in `llm_file_assistant.py`.
  - Gemini can call all tools using function declarations + dispatch.
  - Supports resume folder reading, keyword search, and writing summary files.
- Deliverables
  - Source code and docs: included.
  - `requirements.txt`: included.
  - `sample_data/`: included (you can add your dummy resume files there).
