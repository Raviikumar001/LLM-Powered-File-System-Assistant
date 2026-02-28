"""Gemini-powered file assistant with function/tool calling for fs_tools."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from google import genai
from google.genai import types

from fs_tools import list_files, read_file, search_in_file, write_file

load_dotenv()

ToolFn = Callable[..., Any]


class LLMFileAssistant:
    """Assistant that lets Gemini call local file-system tools."""

    def __init__(
        self,
        model: str | None = None,
        workspace_root: str | None = None,
    ) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set. Add it to your environment or .env file.")

        self.client = genai.Client(api_key=api_key)
        preferred = model or os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")
        self.model = self._select_available_model(preferred)
        self.workspace_root = Path(workspace_root or os.getcwd()).resolve()

        self.tool_map: dict[str, ToolFn] = {
            "read_file": self._safe_read_file,
            "list_files": self._safe_list_files,
            "write_file": self._safe_write_file,
            "search_in_file": self._safe_search_in_file,
        }

        self.tools = [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name="read_file",
                        description="Read a resume file (.txt, .pdf, .docx) and return content plus metadata.",
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "filepath": {"type": "STRING", "description": "Path to file"}
                            },
                            "required": ["filepath"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="list_files",
                        description="List files in a directory, optionally filtered by extension.",
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "directory": {"type": "STRING", "description": "Directory path"},
                                "extension": {
                                    "type": "STRING",
                                    "description": "Optional extension like .txt/.pdf/.docx",
                                },
                            },
                            "required": ["directory"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="write_file",
                        description="Write content to a file. Parent directories are created if needed.",
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "filepath": {"type": "STRING", "description": "Destination path"},
                                "content": {"type": "STRING", "description": "Text content to write"},
                            },
                            "required": ["filepath", "content"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="search_in_file",
                        description="Search case-insensitively for a keyword in file content with context snippets.",
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "filepath": {"type": "STRING", "description": "Path to file"},
                                "keyword": {"type": "STRING", "description": "Search keyword"},
                            },
                            "required": ["filepath", "keyword"],
                        },
                    ),
                ]
            )
        ]

    def _select_available_model(self, preferred_model: str) -> str:
        """
        Select a usable model name. If preferred is unavailable, fall back to a
        listed Gemini model that supports content generation.
        """
        preferred = preferred_model.removeprefix("models/")

        try:
            available = list(self.client.models.list())
        except Exception:
            # Keep preferred if model listing fails; API errors are handled in ask().
            return preferred

        available_names: list[str] = []
        for model in available:
            name = getattr(model, "name", "")
            if not name:
                continue
            clean = name.removeprefix("models/")
            available_names.append(clean)

        if preferred in available_names:
            return preferred

        flash_candidates = [name for name in available_names if "gemini" in name and "flash" in name]
        if flash_candidates:
            chosen = sorted(flash_candidates)[-1]
            print(
                f"[model fallback] requested '{preferred}' is unavailable, using '{chosen}' instead."
            )
            return chosen

        gemini_candidates = [name for name in available_names if "gemini" in name]
        if gemini_candidates:
            chosen = sorted(gemini_candidates)[-1]
            print(
                f"[model fallback] requested '{preferred}' is unavailable, using '{chosen}' instead."
            )
            return chosen

        return preferred

    def _resolve_safe_path(self, path_str: str) -> Path:
        path = Path(path_str)
        if not path.is_absolute():
            path = self.workspace_root / path
        resolved = path.resolve()

        # Guardrail: keep tool calls inside workspace root.
        try:
            resolved.relative_to(self.workspace_root)
        except ValueError as exc:
            raise ValueError(
                f"Path '{path_str}' resolves outside workspace root '{self.workspace_root}'."
            ) from exc

        return resolved

    def _safe_read_file(self, filepath: str) -> dict[str, Any]:
        path = self._resolve_safe_path(filepath)
        return read_file(str(path))

    def _safe_list_files(self, directory: str, extension: str | None = None) -> list[dict[str, Any]]:
        directory_clean = directory.strip()
        if directory_clean.lower() == "resumes":
            sample_data = self.workspace_root / "sample_data"
            if sample_data.exists() and sample_data.is_dir():
                print("[path alias] mapped 'resumes' -> 'sample_data'")
                directory_clean = "sample_data"

        path = self._resolve_safe_path(directory_clean)
        return list_files(str(path), extension=extension)

    def _safe_write_file(self, filepath: str, content: str) -> dict[str, Any]:
        path = self._resolve_safe_path(filepath)
        return write_file(str(path), content)

    def _safe_search_in_file(self, filepath: str, keyword: str) -> dict[str, Any]:
        path = self._resolve_safe_path(filepath)
        return search_in_file(str(path), keyword)

    def _dispatch_tool_call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        print(f"[tool call started] {name} args={args}")
        fn = self.tool_map.get(name)
        if not fn:
            print(f"[tool call failed] {name} unknown tool")
            return {"success": False, "error": f"Unknown tool: {name}"}

        try:
            result = fn(**args)
            if isinstance(result, dict):
                print(f"[tool call completed] {name} success={result.get('success', True)}")
                return result
            print(f"[tool call completed] {name} success=True")
            return {"success": True, "result": result}
        except Exception as exc:  # broad on purpose at tool dispatch boundary
            print(f"[tool call failed] {name} error={exc}")
            return {"success": False, "error": f"Tool '{name}' failed: {exc}"}

    def ask(self, user_query: str) -> str:
        """Send a user query, let Gemini call tools, and return final text response."""
        system_hint = (
            "Use tool calls when file operations are needed. In this project, resume files are stored "
            "under the 'sample_data' folder unless the user specifies another folder."
        )
        messages: list[types.Content] = [
            types.Content(role="user", parts=[types.Part(text=system_hint)]),
            types.Content(role="user", parts=[types.Part(text=user_query)]),
        ]

        while True:
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=messages,
                    config=types.GenerateContentConfig(tools=self.tools),
                )
            except Exception as exc:
                return (
                    "LLM request failed. Check GEMINI_API_KEY and GEMINI_MODEL, "
                    f"then retry. Details: {exc}"
                )

            if not response.candidates:
                return "LLM returned no candidates."

            candidate = response.candidates[0]
            if not candidate.content or not candidate.content.parts:
                return response.text or "LLM returned an empty response."

            parts = candidate.content.parts

            function_calls = [part.function_call for part in parts if part.function_call]
            if not function_calls:
                return response.text or "No response text returned by model."

            tool_parts: list[types.Part] = []

            for call in function_calls:
                args = dict(call.args) if call.args else {}
                tool_result = self._dispatch_tool_call(call.name, args)
                tool_parts.append(
                    types.Part.from_function_response(
                        name=call.name,
                        response={"result": tool_result},
                    )
                )

            # Preserve candidate content exactly (includes thought_signature when present).
            messages.append(candidate.content)
            messages.append(types.Content(role="tool", parts=tool_parts))


def _preview_text(content: str | None, limit: int = 800) -> str:
    if not content:
        return ""
    if len(content) <= limit:
        return content
    return f"{content[:limit]} ...[truncated]"


def _format_size(size_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    size = float(size_bytes)
    unit = units[0]
    for current in units:
        unit = current
        if size < 1024 or current == units[-1]:
            break
        size /= 1024
    if unit == "B":
        return f"{int(size)} {unit}"
    return f"{size:.1f} {unit}"


def _print_result_error(result: dict[str, Any]) -> None:
    print("\nResult: Failed")
    print(f"Error: {result.get('error', 'Unknown error')}")


def _print_list_files_result(result: dict[str, Any]) -> None:
    if not result.get("success"):
        _print_result_error(result)
        return

    files = result.get("result", [])
    if not files:
        print("\nNo files found.")
        return

    visible_files = [f for f in files if not str(f.get("name", "")).startswith(".")]
    hidden_count = len(files) - len(visible_files)
    display_files = visible_files if visible_files else files

    print(f"\nFound {len(display_files)} file(s)")
    print("-" * 94)
    print(f"{'#':<3} {'Name':<32} {'Type':<6} {'Size':<10} {'Modified':<26}")
    print("-" * 94)
    for index, file_item in enumerate(display_files, start=1):
        name = str(file_item.get("name", ""))
        ext = Path(name).suffix.lower() or "-"
        size = _format_size(int(file_item.get("size_bytes", 0)))
        modified = str(file_item.get("modified", ""))
        print(f"{index:<3} {name[:32]:<32} {ext:<6} {size:<10} {modified:<26}")
    print("-" * 94)
    if hidden_count > 0:
        print(f"Note: {hidden_count} hidden file(s) omitted from display (e.g., .DS_Store).")


def _print_read_file_result(result: dict[str, Any]) -> None:
    if not result.get("success"):
        _print_result_error(result)
        return

    metadata = result.get("metadata", {}) or {}
    print("\nResult: Success")
    print(f"File: {result.get('filepath', '-')}")
    print(f"Type: {result.get('filetype', '-')}")
    print(f"Size: {_format_size(int(metadata.get('size_bytes', 0)))}")
    print(f"Modified: {metadata.get('modified', '-')}")
    print(f"Characters: {metadata.get('char_count', 0)}")
    print("\nContent Preview")
    print("-" * 94)
    print(_preview_text(result.get("content")))
    print("-" * 94)


def _print_search_result(result: dict[str, Any]) -> None:
    if not result.get("success"):
        _print_result_error(result)
        return

    match_count = int(result.get("match_count", 0))
    keyword = result.get("keyword", "")
    print("\nResult: Success")
    print(f"File: {result.get('filepath', '-')}")
    print(f"Keyword: {keyword}")
    print(f"Matches: {match_count}")

    if match_count == 0:
        print("No matches found.")
        return

    matches = result.get("matches", [])
    print("\nMatch Contexts")
    print("-" * 94)
    for index, match in enumerate(matches[:10], start=1):
        context = str(match.get("context", "")).replace("\n", " ").strip()
        start = match.get("start", "-")
        end = match.get("end", "-")
        print(f"{index}. [{start}:{end}] {context}")
    if len(matches) > 10:
        print(f"...and {len(matches) - 10} more matches.")
    print("-" * 94)


def _print_write_result(result: dict[str, Any]) -> None:
    if not result.get("success"):
        _print_result_error(result)
        return

    print("\nResult: Success")
    print(f"File written: {result.get('filepath', '-')}")
    print(f"Bytes written: {result.get('bytes_written', 0)}")


def _print_generic_result(result: dict[str, Any]) -> None:
    if result.get("success"):
        print("\nResult: Success")
    else:
        _print_result_error(result)
        return
    for key, value in result.items():
        if key == "success":
            continue
        print(f"{key}: {value}")


def run_cli() -> None:
    assistant = LLMFileAssistant()
    print("LLM File Assistant (Gemini + File Tools)")
    print(f"Workspace root: {assistant.workspace_root}")
    print(f"Active model: {assistant.model}")

    while True:
        print("\nSelect an option:")
        print("1) List files")
        print("2) Read a file")
        print("3) Search keyword in file")
        print("4) Write a file")
        print("5) Ask Gemini (tool-calling)")
        print("0) Exit")

        try:
            choice = input("\nChoice: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return

        if choice == "0":
            print("Exiting.")
            return

        if choice == "1":
            directory = input("Directory (e.g. sample_data): ").strip()
            extension = input("Extension filter optional (.txt/.pdf/.docx): ").strip()
            args = {
                "directory": directory,
                "extension": extension or None,
            }
            result = assistant._dispatch_tool_call("list_files", args)
            _print_list_files_result(result)
            continue

        if choice == "2":
            filepath = input("File path: ").strip()
            result = assistant._dispatch_tool_call("read_file", {"filepath": filepath})
            _print_read_file_result(result)
            continue

        if choice == "3":
            filepath = input("File path: ").strip()
            keyword = input("Keyword: ").strip()
            result = assistant._dispatch_tool_call(
                "search_in_file",
                {"filepath": filepath, "keyword": keyword},
            )
            _print_search_result(result)
            continue

        if choice == "4":
            filepath = input("Output file path: ").strip()
            print("Enter content. Finish with a single line: EOF")
            lines: list[str] = []
            while True:
                line = input()
                if line == "EOF":
                    break
                lines.append(line)
            content = "\n".join(lines)
            result = assistant._dispatch_tool_call(
                "write_file",
                {"filepath": filepath, "content": content},
            )
            _print_write_result(result)
            continue

        if choice == "5":
            query = input("Gemini prompt: ").strip()
            if not query:
                print("Prompt cannot be empty.")
                continue
            answer = assistant.ask(query)
            print(f"\nAssistant:\n{answer}")
            continue

        print("Invalid choice. Select 0-5.")


if __name__ == "__main__":
    run_cli()
