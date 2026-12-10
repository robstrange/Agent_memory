"""Scoped Remote MCP HTTP server (MCPServer + Starlette + Tailscale Serve)."""

from __future__ import annotations

import contextlib
from typing import Any, Literal

from .auth import ScopeAuth
from .config import ALL_CATEGORIES, CONFIDENCE_LEVELS, MemoryConfig, NAMESPACES, SCOPE_READ_MAP
from .embeddings import create_embedding_provider
from .indexer import HybridIndex
from .service import MemoryService


class _BearerAuthASGI:
    """ASGI middleware enforcing 1-to-1 scoped Bearer token authentication."""

    def __init__(
        self,
        app: Any,
        scope_name: str,
        auth: ScopeAuth,
        canonical_path: str | None = None,
    ) -> None:
        self.app = app
        self.scope_name = scope_name
        self.auth = auth
        self.canonical_path = canonical_path

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        auth_header: str | None = None
        for raw_key, raw_val in scope.get("headers", []):
            if raw_key.lower() == b"authorization":
                auth_header = raw_val.decode("latin-1")
                break

        if not self.auth.verify(self.scope_name, auth_header):
            from starlette.responses import JSONResponse  # type: ignore

            response = JSONResponse(
                {"error": "unauthorized", "scope": self.scope_name},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        if self.canonical_path and scope.get("path") == f"{self.canonical_path}/":
            scope = dict(scope)
            scope["path"] = self.canonical_path
            if scope.get("raw_path") == f"{self.canonical_path}/".encode("latin-1"):
                scope["raw_path"] = self.canonical_path.encode("latin-1")

        await self.app(scope, receive, send)


def _build_scoped_mcp(scope_name: str, service: MemoryService):
    from mcp.server.mcpserver import MCPServer  # type: ignore

    mcp = MCPServer(f"agent-memory-{scope_name}")

    @mcp.tool()
    def get_guidance(topic: str | None = None, max_tokens: int = 2500) -> dict[str, Any]:
        """Load core guidance rules and active project summaries for session start."""
        return service.get_guidance(scope=scope_name, topic=topic, max_tokens=max_tokens)

    @mcp.tool()
    def search_memory(
        query: str,
        namespaces: list[Literal["shared", "personal", "work"]] | None = None,
        categories: list[str] | None = None,
        tier: Literal["hot", "cold", "all"] = "all",
        date_from: str | None = None,
        date_to: str | None = None,
        include_historical: bool = False,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Search hot guidance, episodic logs, meetings, research, and transcripts."""
        return service.search_memory(
            scope=scope_name,
            query=query,
            namespaces=namespaces,
            categories=categories,
            tier=tier,
            date_from=date_from,
            date_to=date_to,
            include_historical=include_historical,
            limit=limit,
        )

    @mcp.tool()
    def read_memory(
        doc_id_or_path: str,
        max_chars: int = 16000,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Read full Markdown content (including archived transcripts) by doc_id or path."""
        return service.read_memory(
            scope=scope_name,
            doc_id_or_path=doc_id_or_path,
            max_chars=max_chars,
            offset=offset,
        )

    @mcp.tool()
    def log_memory(
        content: str,
        title: str,
        namespace: Literal["shared", "personal", "work"] | None = None,
        suggested_category: Literal[
            "guidance",
            "people",
            "projects",
            "decisions",
            "journal",
            "meetings",
            "research",
            "transcripts",
        ] = "journal",
        tags: list[str] | None = None,
        is_transcript: bool = False,
        source_client: str = "mcp",
        confidence: Literal["high", "medium", "low"] = "high",
    ) -> dict[str, Any]:
        """Stage a new atomic memory, decision, or transcript into inbox/ (indexed live)."""
        if suggested_category not in ALL_CATEGORIES:
            raise ValueError(f"Unsupported category: {suggested_category}")
        if confidence not in CONFIDENCE_LEVELS:
            raise ValueError(f"Unsupported confidence: {confidence}")
        if namespace is not None and namespace not in NAMESPACES:
            raise ValueError(f"Unsupported namespace: {namespace}")
        return service.log_memory(
            scope=scope_name,
            content=content,
            title=title,
            namespace=namespace,
            suggested_category=suggested_category,
            tags=tags,
            is_transcript=is_transcript,
            source_client=source_client,
            confidence=confidence,
        )

    @mcp.tool()
    def list_recent(
        days: int = 7,
        include_inbox: bool = True,
        limit: int = 20,
    ) -> dict[str, Any]:
        """List recently updated canonical memories and today's inbox items in scope."""
        return service.list_recent(
            scope=scope_name,
            days=days,
            include_inbox=include_inbox,
            limit=limit,
        )

    return mcp


def create_app(config: MemoryConfig, service: MemoryService | None = None):
    """Create the combined Starlette ASGI application mounting /mcp/{work,personal,all}."""
    from mcp.server.transport_security import TransportSecuritySettings  # type: ignore
    from starlette.applications import Starlette  # type: ignore
    from starlette.responses import JSONResponse  # type: ignore
    from starlette.routing import Route  # type: ignore

    if service is None:
        provider = create_embedding_provider(config)
        index = HybridIndex(config.index_db_path, embedding_provider=provider)
        index.index_repo(config.repo_dir, archive_dir=config.archive_dir)
        service = MemoryService(config=config, index=index)

    auth = ScopeAuth.from_config(config)
    mcp_instances = {
        scope_name: _build_scoped_mcp(scope_name, service)
        for scope_name in SCOPE_READ_MAP
    }
    # Tailscale serve handles host routing and TLS inside the private tailnet.
    transport_security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    sub_apps = {
        scope_name: mcp.streamable_http_app(
            streamable_http_path=f"/mcp/{scope_name}",
            json_response=True,
            stateless_http=True,
            transport_security=transport_security,
        )
        for scope_name, mcp in mcp_instances.items()
    }

    async def health(_request: Any) -> JSONResponse:
        status = service.index.get_status()
        return JSONResponse({"status": "ok", **status})

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette):
        async with contextlib.AsyncExitStack() as stack:
            for sub_app in sub_apps.values():
                await stack.enter_async_context(
                    sub_app.router.lifespan_context(sub_app)
                )
            yield

    routes = [Route("/health", health, methods=["GET"])]
    for scope_name, sub_app in sub_apps.items():
        canonical_path = f"/mcp/{scope_name}"
        protected_app = _BearerAuthASGI(
            sub_app,
            scope_name=scope_name,
            auth=auth,
            canonical_path=canonical_path,
        )
        routes.append(Route(canonical_path, endpoint=protected_app))
        routes.append(Route(f"{canonical_path}/", endpoint=protected_app))

    return Starlette(routes=routes, lifespan=lifespan)


def run_server(config: MemoryConfig) -> None:
    """Index repository incrementally and start uvicorn."""
    import uvicorn  # type: ignore

    app = create_app(config)
    uvicorn.run(
        app,
        host=config.mcp_host,
        port=config.mcp_port,
        log_level="info",
    )
