from pathlib import Path

import pytest

from judge_checker import InputError
from judge_checker.io import parse_binary_label, read_records


@pytest.mark.parametrize("value", ["pass", "Pass", " PASS ", "1", 1, 1.0, True, "true", "TRUE"])
def test_parse_binary_accepts_pass(value: object) -> None:
    assert parse_binary_label(value, where="f line 1") == 1


@pytest.mark.parametrize("value", ["fail", "Fail", " FAIL ", "0", 0, 0.0, False, "false", "FALSE"])
def test_parse_binary_accepts_fail(value: object) -> None:
    assert parse_binary_label(value, where="f line 1") == 0


@pytest.mark.parametrize("value", [None, "", "  "])
def test_parse_binary_missing(value: object) -> None:
    assert parse_binary_label(value, where="f line 1") is None


@pytest.mark.parametrize("value", ["yes", 2, 0.5, "maybe"])
def test_parse_binary_rejects(value: object) -> None:
    with pytest.raises(InputError, match="not on the binary scale"):
        parse_binary_label(value, where="labels.jsonl line 14")


def test_parse_binary_rejects_message_is_exact() -> None:
    with pytest.raises(InputError) as exc:
        parse_binary_label("yes", where="labels.jsonl line 14")
    assert str(exc.value) == (
        "labels.jsonl line 14: label 'yes' is not on the binary scale; "
        "expected one of pass/fail, 1/0, true/false"
    )


def test_read_jsonl_skips_blank_lines_and_keeps_line_numbers(tmp_path: Path) -> None:
    p = tmp_path / "a.jsonl"
    p.write_text('{"id": "a"}\n\n{"id": "b"}\n')
    assert read_records(p) == [(1, {"id": "a"}), (3, {"id": "b"})]


def test_read_jsonl_invalid_json_names_line(tmp_path: Path) -> None:
    p = tmp_path / "a.jsonl"
    p.write_text('{"id": "a"}\n{oops\n')
    with pytest.raises(InputError, match=r"a\.jsonl line 2: invalid JSON"):
        read_records(p)


def test_read_jsonl_non_object_line(tmp_path: Path) -> None:
    p = tmp_path / "a.jsonl"
    p.write_text("[1, 2]\n")
    with pytest.raises(InputError, match=r"a\.jsonl line 1: expected a JSON object"):
        read_records(p)


def test_read_csv_line_numbers_start_at_two(tmp_path: Path) -> None:
    p = tmp_path / "a.csv"
    p.write_text("id,output\na,x\nb,y\n")
    assert read_records(p) == [(2, {"id": "a", "output": "x"}), (3, {"id": "b", "output": "y"})]


def test_read_csv_handles_bom_and_crlf(tmp_path: Path) -> None:
    p = tmp_path / "a.csv"
    p.write_bytes(b"\xef\xbb\xbfid,output\r\na,x\r\n")
    records = read_records(p)
    assert records == [(2, {"id": "a", "output": "x"})]


def test_read_csv_quoted_newline_line_numbers(tmp_path: Path) -> None:
    p = tmp_path / "a.csv"
    p.write_text('id,output\na,"two\nlines"\nb,y\n')
    assert [n for n, _ in read_records(p)] == [2, 4]


def test_read_csv_extra_fields_error(tmp_path: Path) -> None:
    p = tmp_path / "a.csv"
    p.write_text("id,output\na,x,surplus\n")
    with pytest.raises(InputError, match=r"a\.csv line 2"):
        read_records(p)


def test_unknown_suffix(tmp_path: Path) -> None:
    p = tmp_path / "a.txt"
    p.write_text("x")
    with pytest.raises(InputError, match=r"\.jsonl.*\.csv"):
        read_records(p)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="nope.jsonl"):
        read_records(tmp_path / "nope.jsonl")


@pytest.mark.parametrize(
    ("name", "text"), [("a.jsonl", ""), ("a.jsonl", "\n\n"), ("a.csv", "id\n")]
)
def test_empty_file_and_header_only_csv(tmp_path: Path, name: str, text: str) -> None:
    p = tmp_path / name
    p.write_text(text)
    with pytest.raises(InputError, match="no rows found"):
        read_records(p)


def test_non_utf8_file(tmp_path: Path) -> None:
    p = tmp_path / "a.jsonl"
    p.write_bytes(b'{"id": "\xff"}\n')
    with pytest.raises(InputError, match="UTF-8"):
        read_records(p)


def test_unterminated_quote_errors_with_start_line(tmp_path: Path) -> None:
    p = tmp_path / "a.csv"
    p.write_text('id,output\na,x\nb,"oops\nc,y\n')
    with pytest.raises(InputError, match=r"a\.csv line 3: .*quote"):
        read_records(p)


def test_duplicate_csv_header_errors(tmp_path: Path) -> None:
    p = tmp_path / "a.csv"
    p.write_text("id,human_label, human_label\na,pass,fail\n")
    with pytest.raises(InputError, match=r"a\.csv line 1: column 'human_label' appears twice"):
        read_records(p)


def test_csv_field_larger_than_default_limit_loads(tmp_path: Path) -> None:
    p = tmp_path / "a.csv"
    p.write_text("id,output\na," + "x" * 200_000 + "\n")
    ((_, record),) = read_records(p)
    assert len(record["output"]) == 200_000


@pytest.mark.parametrize(("value", "expected"), [("1.0", 1), ("0.0", 0)])
def test_parse_binary_accepts_float_strings(value: str, expected: int) -> None:
    assert parse_binary_label(value, where="f line 1") == expected


def test_jsonl_lone_surrogate_is_an_input_error(tmp_path: Path) -> None:
    p = tmp_path / "a.jsonl"
    p.write_text('{"id": "a", "note": "\\ud800"}\n', encoding="utf-8")
    with pytest.raises(InputError, match=r"a\.jsonl line 1: .*(text|character)"):
        read_records(p)


@pytest.mark.parametrize(
    "line",
    [
        '{"id": "a", "human_label": "pass", "human_label": "fail"}',
        '{"id": "a", "metadata": {"group": "x", "group": "y"}}',
    ],
)
def test_jsonl_duplicate_key_is_an_input_error(tmp_path: Path, line: str) -> None:
    # json.loads keeps the last value, so a repeated label was silently the
    # second one; CSV headers and YAML judge files already refuse duplicates.
    p = tmp_path / "labels.jsonl"
    p.write_text('{"id": "b", "human_label": "pass"}\n' + line + "\n", encoding="utf-8")
    with pytest.raises(InputError, match=r"labels\.jsonl line 2: duplicate key"):
        read_records(p)
