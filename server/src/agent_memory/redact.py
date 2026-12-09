"""Deterministic secret and sensitive credential scanner/redactor."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

from .config import NAMESPACES

PLACEHOLDER_TOKENS = (
    "redacted",
    "example",
    "placeholder",
    "your_",
    "changeme",
    "dummy",
    "sample",
    "xxxx",
    "<token>",
    "<secret>",
)


@dataclass(frozen=True)
class SecretFinding:
    """Single detected credential or sensitive token span."""

    rule: str
    line: int
    match_preview: str
    start: int
    end: int


@dataclass(frozen=True)
class FileSecretFinding:
    """Secret finding associated with a repository file path."""

    path: str
    finding: SecretFinding


@dataclass(frozen=True)
class _Rule:
    name: str
    pattern: re.Pattern[str]
    capture_group: int = 0
    min_entropy: float = 0.0
    luhn_check: bool = False


RULES: tuple[_Rule, ...] = (
    _Rule(
        name="PEM_PRIVATE_KEY",
        pattern=re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
    ),
    _Rule(
        name="AWS_ACCESS_KEY",
        pattern=re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ),
    _Rule(
        name="GITHUB_TOKEN",
        pattern=re.compile(
            r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}\b"
        ),
    ),
    _Rule(
        name="GOOGLE_API_KEY",
        pattern=re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"),
    ),
    _Rule(
        name="ANTHROPIC_API_KEY",
        pattern=re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{20,}\b"),
    ),
    _Rule(
        name="OPENAI_API_KEY",
        pattern=re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9\-_]{20,}\b"),
    ),
    _Rule(
        name="SLACK_TOKEN",
        pattern=re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    ),
    _Rule(
        name="JWT",
        pattern=re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
    _Rule(
        name="BEARER_TOKEN",
        pattern=re.compile(r"(?i)\bBearer\s+([A-Za-z0-9\-._~+/]{20,}=*)"),
        capture_group=1,
        min_entropy=3.2,
    ),
    _Rule(
        name="GENERIC_SECRET_ASSIGNMENT",
        pattern=re.compile(
            r"""(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|client[_-]?secret)\s*[:=]\s*["']?([A-Za-z0-9\-._~+/=!@#$%^&*]{16,})["']?"""
        ),
        capture_group=1,
        min_entropy=3.3,
    ),
    _Rule(
        name="PAYMENT_CARD",
        pattern=re.compile(r"(?<!\d)(?:\d[ -]?){13,18}\d(?!\d)"),
        luhn_check=True,
    ),
)


def _shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    counts: dict[str, int] = {}
    for ch in value:
        counts[ch] = counts.get(ch, 0) + 1
    length = len(value)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _is_luhn_valid(candidate: str) -> bool:
    digits = [int(ch) for ch in candidate if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    # Reject trivial repeated digits like 0000000000000
    if len(set(digits)) <= 1:
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, digit in enumerate(digits):
        if idx % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def _looks_like_placeholder(value: str) -> bool:
    lowered = value.lower()
    if lowered.startswith("$") or "[redacted:" in lowered:
        return True
    return any(marker in lowered for marker in PLACEHOLDER_TOKENS)


def _preview(value: str) -> str:
    if len(value) <= 10:
        return "***"
    return f"{value[:4]}...{value[-4:]}"


def scan_text(text: str) -> list[SecretFinding]:
    """Return non-overlapping secret findings ordered by position."""
    raw_findings: list[tuple[int, SecretFinding]] = []

    for priority, rule in enumerate(RULES):
        for match in rule.pattern.finditer(text):
            start = match.start(rule.capture_group)
            end = match.end(rule.capture_group)
            secret_val = text[start:end]

            if _looks_like_placeholder(secret_val):
                continue
            if rule.min_entropy > 0 and _shannon_entropy(secret_val) < rule.min_entropy:
                continue
            if rule.luhn_check:
                # Require spaces or pure digits (skip hyphenated phone/date-like strings unless standard 4-4-4-4)
                if "-" in secret_val and not re.fullmatch(r"\d{4}(?:-\d{4}){3}", secret_val):
                    continue
                if not _is_luhn_valid(secret_val):
                    continue

            line = text.count("\n", 0, start) + 1
            raw_findings.append(
                (
                    priority,
                    SecretFinding(
                        rule=rule.name,
                        line=line,
                        match_preview=_preview(secret_val),
                        start=start,
                        end=end,
                    ),
                )
            )

    # Sort by start offset, then rule priority (specific rules win over generic ones).
    raw_findings.sort(key=lambda item: (item[1].start, item[0], -(item[1].end - item[1].start)))

    accepted: list[SecretFinding] = []
    for _, finding in raw_findings:
        overlaps = any(
            not (finding.end <= existing.start or finding.start >= existing.end)
            for existing in accepted
        )
        if not overlaps:
            accepted.append(finding)

    accepted.sort(key=lambda f: f.start)
    return accepted


def redact_text(text: str) -> tuple[str, list[SecretFinding]]:
    """Replace detected secrets with [REDACTED:<RULE>] markers."""
    findings = scan_text(text)
    if not findings:
        return text, []

    chunks: list[str] = []
    cursor = 0
    for finding in findings:
        chunks.append(text[cursor : finding.start])
        chunks.append(f"[REDACTED:{finding.rule}]")
        cursor = finding.end
    chunks.append(text[cursor:])
    return "".join(chunks), findings


def scan_repo(repo_root: Path) -> list[FileSecretFinding]:
    """Scan all memory and metadata files in the repository for leaked secrets."""
    findings: list[FileSecretFinding] = []
    scan_roots = [repo_root / ns for ns in NAMESPACES] + [repo_root / "inbox", repo_root / "meta"]

    for root in scan_roots:
        if not root.is_dir():
            continue
        for file_path in sorted(root.rglob("*")):
            if not file_path.is_file() or file_path.suffix not in (".md", ".jsonl"):
                continue
            text = file_path.read_text(encoding="utf-8")
            rel = file_path.relative_to(repo_root).as_posix()
            for finding in scan_text(text):
                findings.append(FileSecretFinding(path=rel, finding=finding))

    return findings
