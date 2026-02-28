"""Core file system tools for reading, listing, writing, and searching resume files."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from docx import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}


def _stat_metadata(path: Path) -> dict[str, Any]:
    """Build common metadata for a file path."""
    stat = path.stat()
    return {
        "name": path.name,
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
    }


def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _read_docx(path: Path) -> str:
    doc = Document(str(path))
    return "\n".join(paragraph.text for paragraph in doc.paragraphs)


def read_file(filepath: str) -> dict[str, Any]:
    """
    Read a .txt, .pdf, or .docx file and return structured content + metadata.

    Returns:
        {
            "success": bool,
            "filepath": str,
            "filetype": str | None,
            "content": str | None,
            "metadata": dict | None,
            "error": str | None,
        }
    """
    path = Path(filepath)

    if not path.exists():
        return {
            "success": False,
            "filepath": str(path),
            "filetype": None,
            "content": None,
            "metadata": None,
            "error": f"File not found: {filepath}",
        }

    if not path.is_file():
        return {
            "success": False,
            "filepath": str(path),
            "filetype": None,
            "content": None,
            "metadata": None,
            "error": f"Path is not a file: {filepath}",
        }

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return {
            "success": False,
            "filepath": str(path),
            "filetype": ext,
            "content": None,
            "metadata": None,
            "error": f"Unsupported file type: {ext}",
        }

    try:
        if ext == ".txt":
            content = _read_txt(path)
        elif ext == ".pdf":
            content = _read_pdf(path)
        else:
            content = _read_docx(path)

        metadata = _stat_metadata(path)
        metadata["char_count"] = len(content)

        return {
            "success": True,
            "filepath": str(path.resolve()),
            "filetype": ext,
            "content": content,
            "metadata": metadata,
            "error": None,
        }
    except Exception as exc:  # broad on purpose for graceful failure at tool boundary
        return {
            "success": False,
            "filepath": str(path),
            "filetype": ext,
            "content": None,
            "metadata": None,
            "error": f"Failed to read file: {exc}",
        }


def list_files(directory: str, extension: str | None = None) -> list[dict[str, Any]]:
    """
    List files in a directory, optionally filtering by extension.

    Args:
        directory: Directory to scan.
        extension: Optional extension filter (e.g. ".pdf", "txt").

    Returns:
        List of file metadata dicts.
    """
    base = Path(directory)
    if not base.exists() or not base.is_dir():
        return []

    extension_filter = None
    if extension:
        extension_filter = extension.lower().strip()
        if not extension_filter.startswith("."):
            extension_filter = f".{extension_filter}"

    results: list[dict[str, Any]] = []
    for item in sorted(base.iterdir(), key=lambda p: p.name.lower()):
        if not item.is_file():
            continue
        if extension_filter and item.suffix.lower() != extension_filter:
            continue

        metadata = _stat_metadata(item)
        results.append(metadata)

    return results


def write_file(filepath: str, content: str) -> dict[str, Any]:
    """
    Write text content to a file, creating parent directories when needed.

    Returns:
        {
            "success": bool,
            "filepath": str,
            "bytes_written": int | None,
            "error": str | None,
        }
    """
    path = Path(filepath)

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = content.encode("utf-8")
        path.write_text(content, encoding="utf-8")
        return {
            "success": True,
            "filepath": str(path.resolve()),
            "bytes_written": len(encoded),
            "error": None,
        }
    except Exception as exc:  # broad on purpose for graceful failure at tool boundary
        return {
            "success": False,
            "filepath": str(path),
            "bytes_written": None,
            "error": f"Failed to write file: {exc}",
        }


def search_in_file(filepath: str, keyword: str) -> dict[str, Any]:
    """
    Search for keyword matches in a file (case-insensitive) with local context.

    Returns:
        {
            "success": bool,
            "filepath": str,
            "keyword": str,
            "match_count": int,
            "matches": [
                {
                    "match": str,
                    "start": int,
                    "end": int,
                    "context": str,
                }
            ],
            "error": str | None,
        }
    """
    if not keyword:
        return {
            "success": False,
            "filepath": filepath,
            "keyword": keyword,
            "match_count": 0,
            "matches": [],
            "error": "Keyword must not be empty",
        }

    file_result = read_file(filepath)
    if not file_result["success"]:
        return {
            "success": False,
            "filepath": filepath,
            "keyword": keyword,
            "match_count": 0,
            "matches": [],
            "error": file_result["error"],
        }

    content = file_result["content"] or ""
    pattern = re.compile(re.escape(keyword), flags=re.IGNORECASE)
    matches: list[dict[str, Any]] = []

    context_window = 80
    for match in pattern.finditer(content):
        start, end = match.span()
        left = max(0, start - context_window)
        right = min(len(content), end + context_window)
        matches.append(
            {
                "match": content[start:end],
                "start": start,
                "end": end,
                "context": content[left:right],
            }
        )

    return {
        "success": True,
        "filepath": str(Path(filepath).resolve()),
        "keyword": keyword,
        "match_count": len(matches),
        "matches": matches,
        "error": None,
    }
