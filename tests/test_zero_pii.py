"""Automated Zero-PII & secrets check across tracked repository files using generic regex patterns."""

from __future__ import annotations

import re
from pathlib import Path

PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "local_home_path",
        re.compile(r"(?:/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/|C:\\Users\\[a-zA-Z0-9._-]+\\)"),
    ),
    (
        "iban",
        re.compile(r"\b[A-Z]{2}\d{2}[A-Z]\d{10}[0-9A-Z]{12}\b"),
    ),
    (
        "personal_email",
        re.compile(r"\b[a-zA-Z0-9_.+-]+@(?!example\.(?:com|org)|users\.noreply\.github\.com)[a-zA-Z0-9-]+\.[a-zA-Z]{2,}\b"),
    ),
    (
        "bank_statement_export_filename",
        re.compile(r"(?:account-statement_\d{4}|estratto[-_]conto[-_]\d{4})", re.IGNORECASE),
    ),
    (
        "unmasked_card_number",
        re.compile(r"\b(?:\d{4}[- ]){3}\d{4}\b"),
    ),
)

SCAN_EXTENSIONS = {".py", ".md", ".toml", ".ipynb", ".tsv", ".csv", ".txt", ".json", ".yml", ".yaml"}
IGNORED_DATA_FILES = {
    "merchants_registry.json",
    "italian_locations.json",
    "sample_preview_500.csv",
}


def test_repository_contains_no_pii() -> None:
    root = Path(__file__).resolve().parent.parent
    self_path = Path(__file__).resolve()
    violations = []
    for path in root.rglob("*"):
        if not path.is_file() or path.resolve() == self_path:
            continue
        if any(
            part in {".venv", ".git", "__pycache__", ".pytest_cache", "private_notes"} or part.endswith(".egg-info")
            for part in path.parts
        ):
            continue
        if path.name == "LICENSE" or path.suffix.lower() not in SCAN_EXTENSIONS:
            continue
        # Skip gitignored generated data artifacts
        if path.name.endswith("_dataset.jsonl") or path.name in IGNORED_DATA_FILES:
            continue

        content = path.read_text(encoding="utf-8", errors="ignore")
        for label, pattern in PII_PATTERNS:
            match = pattern.search(content)
            if match:
                violations.append(f"{path.relative_to(root)} matched {label}: {match.group(0)!r}")

    assert not violations, "PII / sensitive references found:\n" + "\n".join(violations)
