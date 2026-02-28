from pathlib import Path

import llm_file_assistant as assistant_module


class DummyClient:
    def __init__(self, api_key: str):
        self.api_key = api_key



def test_rejects_path_outside_workspace(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(assistant_module.genai, "Client", DummyClient)

    assistant = assistant_module.LLMFileAssistant(workspace_root=str(tmp_path))
    outside = tmp_path.parent / "outside.txt"

    result = assistant._dispatch_tool_call("read_file", {"filepath": str(outside)})
    assert result["success"] is False
    assert "outside workspace root" in result["error"]



def test_dispatch_unknown_tool(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(assistant_module.genai, "Client", DummyClient)

    assistant = assistant_module.LLMFileAssistant(workspace_root=str(tmp_path))
    result = assistant._dispatch_tool_call("not_a_real_tool", {})

    assert result["success"] is False
    assert "Unknown tool" in result["error"]
