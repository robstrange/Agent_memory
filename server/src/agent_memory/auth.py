"""Scoped Bearer token authentication for Tailscale MCP endpoints."""

from __future__ import annotations

import hmac
import secrets

from .config import MemoryConfig, SCOPE_READ_MAP


def generate_tokens() -> dict[str, str]:
    """Generate fresh high-entropy scoped Bearer tokens."""
    return {
        "MCP_TOKEN_WORK": secrets.token_urlsafe(32),
        "MCP_TOKEN_PERSONAL": secrets.token_urlsafe(32),
        "MCP_TOKEN_ALL": secrets.token_urlsafe(32),
    }


class ScopeAuth:
    """Fail-closed constant-time Bearer token verifier bound 1-to-1 per scope."""

    def __init__(self, scope_tokens: dict[str, str]) -> None:
        self._scope_tokens = {
            scope: token.strip()
            for scope, token in scope_tokens.items()
            if scope in SCOPE_READ_MAP and token and token.strip()
        }

    @classmethod
    def from_config(cls, config: MemoryConfig) -> "ScopeAuth":
        return cls(
            {
                "work": config.mcp_token_work,
                "personal": config.mcp_token_personal,
                "all": config.mcp_token_all,
            }
        )

    def verify(self, scope: str, authorization_header: str | None) -> bool:
        """Return True iff authorization_header matches the exact token for scope."""
        expected = self._scope_tokens.get(scope)
        if not expected or not authorization_header:
            return False

        parts = authorization_header.strip().split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False

        provided = parts[1].strip()
        if not provided:
            return False

        return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
