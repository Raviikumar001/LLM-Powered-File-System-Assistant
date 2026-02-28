from pathlib import Path

from fs_tools import list_files, read_file, search_in_file, write_file


def test_write_and_read_txt_file(tmp_path: Path) -> None:
    target = tmp_path / "resume_test.txt"
    write_result = write_file(str(target), "Python developer with Django experience")

    assert write_result["success"] is True
    assert write_result["bytes_written"] > 0

    read_result = read_file(str(target))
    assert read_result["success"] is True
    assert "Python developer" in (read_result["content"] or "")
    assert read_result["metadata"]["name"] == "resume_test.txt"


def test_list_files_with_extension_filter(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "b.pdf").write_text("fake", encoding="utf-8")
    (tmp_path / "nested").mkdir()

    txt_files = list_files(str(tmp_path), ".txt")
    assert len(txt_files) == 1
    assert txt_files[0]["name"] == "a.txt"

    all_files = list_files(str(tmp_path))
    assert len(all_files) == 2


def test_search_in_file_case_insensitive(tmp_path: Path) -> None:
    target = tmp_path / "resume.txt"
    target.write_text("Experienced PYTHON engineer and python mentor.", encoding="utf-8")

    result = search_in_file(str(target), "python")
    assert result["success"] is True
    assert result["match_count"] == 2
    assert len(result["matches"]) == 2


def test_read_file_missing_file() -> None:
    result = read_file("/definitely/not/found.txt")
    assert result["success"] is False
    assert "File not found" in (result["error"] or "")


def test_search_requires_non_empty_keyword(tmp_path: Path) -> None:
    target = tmp_path / "resume.txt"
    target.write_text("Some text", encoding="utf-8")

    result = search_in_file(str(target), "")
    assert result["success"] is False
    assert "must not be empty" in (result["error"] or "")
