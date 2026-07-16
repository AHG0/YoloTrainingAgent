"""Small, explicit API-key RBAC boundary for local and deployed operation."""
from __future__ import annotations

import logging
import secrets
from dataclasses import dataclass
from typing import Literal

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse, Response

from backend.app.core.config import settings

Role = Literal["viewer", "operator", "admin"]
ROLE_LEVEL: dict[Role, int] = {"viewer": 1, "operator": 2, "admin": 3}
PUBLIC_PATHS = {"/api/health", "/api/ready", "/docs", "/openapi.json", "/redoc"}


@dataclass(frozen=True)
class Principal:
    role: Role
    actor_id: str


def _presented_key(request: Request) -> str:
    direct = request.headers.get("x-api-key", "").strip()
    if direct:
        return direct
    authorization = request.headers.get("authorization", "").strip()
    scheme, _, token = authorization.partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def authenticate_api_key(presented: str) -> Principal | None:
    if not presented:
        return None
    candidates: tuple[tuple[Role, str], ...] = (
        ("admin", settings.api_admin_key),
        ("operator", settings.api_operator_key),
        ("viewer", settings.api_viewer_key),
    )
    for role, expected in candidates:
        if expected and secrets.compare_digest(presented, expected):
            return Principal(role=role, actor_id=f"api_key:{role}")
    return None


def required_role(request: Request) -> Role:
    if request.url.path.startswith("/api/system/services/"):
        return "admin"
    if request.method.upper() in {"GET", "HEAD", "OPTIONS"}:
        return "viewer"
    return "operator"


class ApiKeyAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        protected_surface = request.url.path.startswith("/api") or request.url.path == "/metrics"
        if (
            not protected_surface
            or not settings.api_auth_enabled
            or request.method.upper() == "OPTIONS"
            or request.url.path in PUBLIC_PATHS
        ):
            request.state.principal = Principal(role="admin", actor_id="local-development")
            return await call_next(request)

        principal = authenticate_api_key(_presented_key(request))
        if principal is None:
            return JSONResponse(
                status_code=401,
                content={"detail": "需要有效的 API Key"},
                headers={"WWW-Authenticate": "ApiKey"},
            )
        minimum = required_role(request)
        if ROLE_LEVEL[principal.role] < ROLE_LEVEL[minimum]:
            return JSONResponse(status_code=403, content={"detail": f"此操作需要 {minimum} 权限"})
        request.state.principal = principal
        response = await call_next(request)
        response.headers["X-Authenticated-Role"] = principal.role
        return response


def record_security_audit(
    *,
    event_type: str,
    aggregate_id: str,
    principal: Principal,
    payload: dict[str, object],
) -> None:
    """Persist sensitive control operations when the SQL audit store is active."""
    try:
        from backend.app.db.core_repositories import AuditEvent
        from backend.app.stores import audit_event_store

        if audit_event_store is not None:
            audit_event_store.append(
                AuditEvent(
                    aggregate_type="system_service",
                    aggregate_id=aggregate_id,
                    event_type=event_type,
                    actor_type="user",
                    actor_id=principal.actor_id,
                    payload=payload,
                )
            )
            return
    except Exception:
        logging.getLogger("gdsagent.security").exception("failed to persist security audit")
    logging.getLogger("gdsagent.security").info(
        "security operation",
        extra={"event_type": event_type, "aggregate_id": aggregate_id, "actor": principal.actor_id},
    )
