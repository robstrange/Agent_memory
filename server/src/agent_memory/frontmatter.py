"""YAML frontmatter parser and serializer (stdlib-first with optional PyYAML)."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any


class FrontmatterError(ValueError):
    """Raised when Markdown YAML frontmatter is missing or malformed."""


def _strip_inline_comment(value: str) -> str:
    """Strip an unquoted trailing # comment."""
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(value):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quote == '"':
            escaped = True
            continue
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            continue
        if ch == "#" and in_quote is None and (idx == 0 or value[idx - 1].isspace()):
            return value[:idx].rstrip()
    return value.strip()


def _parse_scalar(raw: str) -> Any:
    """Parse a scalar or inline JSON-style list from frontmatter."""
    cleaned = _strip_inline_comment(raw.strip())
    if cleaned == "" or cleaned in ("null", "~"):
        return None
    if cleaned == "true":
        return True
    if cleaned == "false":
        return False

    if cleaned.startswith("[") and cleaned.endswith("]"):
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            inner = cleaned[1:-1].strip()
            if not inner:
                return []
            return [_parse_scalar(part) for part in inner.split(",")]

    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        if cleaned[0] == '"':
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                return cleaned[1:-1]
        return cleaned[1:-1].replace("''", "'")

    if cleaned.isdigit() or (cleaned.startswith("-") and cleaned[1:].isdigit()):
        return int(cleaned)

    return cleaned


def _parse_yaml_subset(block: str) -> dict[str, Any]:
    """Parse flat YAML key-value pairs and block lists using Python stdlib."""
    data: dict[str, Any] = {}
    lines = block.splitlines()
    idx = 0

    while idx < len(lines):
        raw_line = lines[idx]
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue

        if raw_line[0].isspace():
            raise FrontmatterError(f"Unexpected indentation in frontmatter: {raw_line!r}")
        if ":" not in raw_line:
            raise FrontmatterError(f"Expected 'key: value' in frontmatter: {raw_line!r}")

        key, raw_val = raw_line.split(":", 1)
        key = key.strip()
        if not key:
            raise FrontmatterError(f"Empty key in frontmatter line: {raw_line!r}")

        val_part = _strip_inline_comment(raw_val.strip())
        if val_part == "":
            # Check for an indented block list on following lines.
            items: list[Any] = []
            lookahead = idx + 1
            while lookahead < len(lines):
                next_line = lines[lookahead]
                next_stripped = next_line.strip()
                if not next_stripped or next_stripped.startswith("#"):
                    lookahead += 1
                    continue
                if next_line[0].isspace() and next_stripped.startswith("-"):
                    item_raw = next_stripped[1:].strip()
                    items.append(_parse_scalar(item_raw))
                    lookahead += 1
                    continue
                break

            if items:
                data[key] = items
                idx = lookahead
                continue
            data[key] = None
            idx += 1
            continue

        data[key] = _parse_scalar(val_part)
        idx += 1

    return data


def _normalize_parsed_values(obj: Any) -> Any:
    """Normalize PyYAML date/datetime objects to ISO-8601 strings."""
    if isinstance(obj, dt.datetime):
        return obj.isoformat().replace("+00:00", "Z")
    if isinstance(obj, dt.date):
        return obj.isoformat()
    if isinstance(obj, list):
        return [_normalize_parsed_values(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): _normalize_parsed_values(v) for k, v in obj.items()}
    return obj


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split Markdown text into (frontmatter_dict, markdown_body)."""
    normalized = text.replace("\r\n", "\n")
    lines = normalized.split("\n")
    if not lines or lines[0].strip() != "---":
        raise FrontmatterError("File must begin with '---' frontmatter delimiter.")

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        raise FrontmatterError("Closing '---' frontmatter delimiter not found.")

    raw_yaml = "\n".join(lines[1:end_idx])
    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")

    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(raw_yaml)
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise FrontmatterError("Frontmatter must deserialize to a mapping.")
        return _normalize_parsed_values(loaded), body
    except ImportError:
        return _parse_yaml_subset(raw_yaml), body


def _format_yaml_value(value: Any) -> str:
    """Serialize a scalar value safely for YAML frontmatter."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def dump_frontmatter(metadata: dict[str, Any], body: str) -> str:
    """Render metadata dict and Markdown body into canonical frontmatter format."""
    lines = ["---"]
    for key, value in metadata.items():
        if isinstance(value, list):
            if not value:
                lines.append(f"{key}: []")
            else:
                lines.append(f"{key}:")
                for item in value:
                    lines.append(f"  - {_format_yaml_value(item)}")
        else:
            lines.append(f"{key}: {_format_yaml_value(value)}")
    lines.append("---")
    cleaned_body = body.strip("\n")
    if cleaned_body:
        return "\n".join(lines) + "\n\n" + cleaned_body + "\n"
    return "\n".join(lines) + "\n"
