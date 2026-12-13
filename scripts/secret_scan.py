"""Fail (exit 1) if anything that looks like a credential is in files that would be committed.

    python scripts/secret_scan.py          # scan the repo (respects .gitignore via `git ls-files` if available)

Runs in the pre-commit hook and in CI. Deliberately dependency-free so it works everywhere.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "outputs", "data", "__pycache__", ".pytest_cache", "node_modules"}
SKIP_FILES = {"secret_scan.py"}  # contains the patterns themselves
ALLOW_MARKER = "secret-scan: allow"  # put on a line holding an obviously FAKE key (tests only)

PATTERNS = {
    "Anthropic key": re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    "OpenAI key": re.compile(r"sk-(?:proj-)?[A-Za-z0-9]{32,}"),
    "Google API key": re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    "Filled-in .env secret": re.compile(
        r"^\s*(ADZUNA_APP_KEY|ADZUNA_APP_ID|RAPIDAPI_KEY|ANTHROPIC_API_KEY|OPENAI_API_KEY|GOOGLE_API_KEY|GROQ_API_KEY)[ \t]*=[ \t]*['\"]?[A-Za-z0-9_\-]{8,}",
        re.M),
    "Adzuna key in URL": re.compile(r"app_key=[0-9a-f]{20,}"),
    "RapidAPI key in header": re.compile(r"(?i)x-rapidapi-key['\"]?\s*[:=]\s*['\"][A-Za-z0-9]{30,}"),
    "Private key": re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}


def candidate_files() -> list[Path]:
    try:  # files git would commit: tracked + untracked-but-not-ignored
        out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.split()
        files = [ROOT / f for f in out]
    except (subprocess.CalledProcessError, FileNotFoundError):
        files = [p for p in ROOT.rglob("*") if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS)]
    return [f for f in files if f.is_file() and f.name not in SKIP_FILES and f.suffix not in {".png", ".jpg", ".zip"}]


def main() -> int:
    findings = []
    for f in candidate_files():
        if f.name == ".env":
            findings.append((f, 0, ".env file would be committed"))
            continue
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for name, pat in PATTERNS.items():
            for m in pat.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                if ALLOW_MARKER in text.splitlines()[line - 1]:
                    continue  # deliberately fake key in a test fixture
                findings.append((f, line, name))
    for f, line, name in findings:
        print(f"SECRET? {f.relative_to(ROOT)}:{line}: {name}")
    if findings:
        print(f"\n{len(findings)} possible secret(s). Remove them (and rotate the key) before committing.")
        return 1
    print("secret scan: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
