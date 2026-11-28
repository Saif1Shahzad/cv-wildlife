from src.baseline.parse import parse_output

C = ["Roe Deer", "Red Fox", "Wild_Boar"]


def test_ok():
    assert parse_output("Roe Deer|High", C) == {"label": "Roe Deer", "conf": "High", "status": "ok"}


def test_case_underscore_insensitive():
    assert parse_output("wild boar | low", C)["label"] == "Wild_Boar"


def test_empty():
    assert parse_output("EMPTY|High", C) == {"label": "EMPTY", "conf": "High", "status": "ok"}


def test_parse_error():
    assert parse_output("I think it's a deer", C)["status"] == "parse_error"


def test_trailing_text_lines_ignored():
    assert parse_output("\nRed Fox|Low\nbecause of the tail", C)["label"] == "Red Fox"


def test_invalid_label():
    r = parse_output("Unicorn|High", C)
    assert r["status"] == "invalid_label" and r["label"] == "Unicorn"
