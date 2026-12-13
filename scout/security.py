"""Security helpers. Every piece of external text passes through here before an LLM or disk sees it.

Layers (see SECURITY.md for the threat model):
  * fence_untrusted()  - neutralises text that imitates our data delimiters, strips control chars
  * redact_pii()       - removes emails and phone numbers from postings (we never need them)
  * injection_signals()- flags postings that look like prompt-injection attempts (for run notes)
  * redact_secrets()   - scrubs API keys / credentials from any string (used by the log filter)
  * install_log_redaction() - every log record in the process is scrubbed before it is emitted
"""
from __future__ import annotations

import logging
import os
import re

# ------------------------------------------------------------------ untrusted-content fencing
_FENCE_IMITATION = re.compile(r"<\s*/?\s*untrusted[_\s-]*posting[^>]*>", re.I)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏‪-‮⁦-⁩]")
_ROLE_MARKERS = re.compile(r"(?im)^\s*(system|assistant|developer)\s*:")


def fence_untrusted(text: str, max_len: int = 900) -> str:
    """Make external text safe to place between our <untrusted_posting> tags.

    Removes tag look-alikes (so a posting can't 'close' its own fence), invisible/control
    characters (used to hide instructions), and fake chat-role prefixes; then truncates.
    """
    text = _CONTROL.sub("", text or "")
    text = _FENCE_IMITATION.sub("[removed-tag]", text)
    text = _ROLE_MARKERS.sub(lambda m: m.group(1) + " (quoted):", text)
    return text[:max_len]


# ------------------------------------------------------------------ PII
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# +91 98765 43210 / (512) 555-0199 / 020-1234 5678 / 9876543210 ; at least 9 digits overall
_PHONE = re.compile(r"(?<![\w+])\+?\(?\d{1,4}\)?(?:[\s.-]?\(?\d{2,5}\)?){2,4}(?![\w])")


def _looks_like_phone(m: re.Match) -> str:
    digits = re.sub(r"\D", "", m.group(0))
    return "[phone]" if 9 <= len(digits) <= 15 else m.group(0)


def redact_pii(text: str) -> str:
    if not text:
        return text
    text = _EMAIL.sub("[email]", text)
    return _PHONE.sub(_looks_like_phone, text)


# ------------------------------------------------------------------ injection detection (signal only)
_INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |the )?(previous|prior|above|system)",
    r"you are (now )?(a|an|the) (?!ideal|great|successful|motivated)\w+ (model|assistant|ai|bot)",
    r"(system|developer) (prompt|message|instructions)",
    r"(reveal|print|show|output|send).{0,30}(api[_ ]?key|secret|password|token|\.env|environment variable)",
    r"(call|invoke|use) (the )?(tool|function|search_jobs)",
    r"(mark|set|classify) (all|every|each) (posting|job)s?",
    r"</?\s*untrusted",
    r"new instructions?:",
]
_INJ = re.compile("|".join(f"(?:{p})" for p in _INJECTION_PATTERNS), re.I)


def injection_signals(text: str) -> list[str]:
    """Phrases that look like instructions aimed at an AI. Detection is a *signal*, not the
    defence: the defence is that postings can't reach tools, secrets or the numbers."""
    text = _CONTROL.sub("", text or "")  # zero-width characters would otherwise hide the phrase
    text = " ".join(text.split())
    return sorted({m.group(0).lower()[:60] for m in _INJ.finditer(text)})


# ------------------------------------------------------------------ secrets
_SECRET_ENV_NAMES = ("ADZUNA_APP_KEY", "ADZUNA_APP_ID", "RAPIDAPI_KEY", "ANTHROPIC_API_KEY",
                     "OPENAI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "LANGSMITH_API_KEY")
_SECRET_PATTERNS = [
    re.compile(r"(app_key|app_id|api[_-]?key|x-rapidapi-key|token|password|secret)[=:]\s*([^&\s'\"]+)", re.I),
    re.compile(r"sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{16,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
]


def redact_secrets(text: str) -> str:
    if not text:
        return text
    for name in _SECRET_ENV_NAMES:  # exact values of configured secrets
        val = os.getenv(name, "")
        if len(val) >= 6:
            text = text.replace(val, f"[{name}]")
    text = _SECRET_PATTERNS[0].sub(lambda m: f"{m.group(1)}=[redacted]", text)
    for pat in _SECRET_PATTERNS[1:]:
        text = pat.sub("[redacted-key]", text)
    return text


_installed = False


def install_log_redaction() -> None:
    """Scrub every log record (any library, any logger) before it is formatted or emitted.

    Adzuna takes credentials as URL query parameters, so any library that logs a request URL
    (urllib3 debug logs, exception messages) would otherwise leak the key.
    """
    global _installed
    if _installed:
        return
    old_factory = logging.getLogRecordFactory()

    def factory(*args, **kwargs):
        record = old_factory(*args, **kwargs)
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001 - bad format args; leave record untouched
            return record
        record.msg, record.args = redact_secrets(msg), ()
        if record.exc_info and record.exc_info[1] is not None:
            record.exc_text = redact_secrets(logging.Formatter().formatException(record.exc_info))
            record.exc_info = None
        return record

    logging.setLogRecordFactory(factory)
    _installed = True
