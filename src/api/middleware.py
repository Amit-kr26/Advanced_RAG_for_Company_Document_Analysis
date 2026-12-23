import hmac
import logging
import threading
import time
import uuid
from collections import deque

from fastapi import Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)


class AppError(Exception):
    def __init__(self, status_code, code, message):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class RateLimiter:
    def __init__(self, per_minute):
        self.per_minute = per_minute
        self.hits = {}
        self.lock = threading.Lock()

    def blocked(self, key):
        now = time.monotonic()
        with self.lock:
            return sum(1 for hit in self.hits.get(key, ()) if now - hit <= 60) >= self.per_minute

    def check(self, key, cost=1):
        now = time.monotonic()
        with self.lock:
            if len(self.hits) > 10000:
                stale = [name for name, queue in self.hits.items() if not queue or now - queue[-1] > 60]
                for name in stale:
                    del self.hits[name]
            queue = self.hits.setdefault(key, deque())
            while queue and now - queue[0] > 60:
                queue.popleft()
            if len(queue) + cost > self.per_minute:
                raise AppError(429, "rate_limited", "Rate limit exceeded")
            queue.extend([now] * cost)


class RedisRateLimiter:
    """Same contract as RateLimiter, shared across processes (fixed one-minute window)."""

    def __init__(self, client, name, per_minute):
        self.client = client
        self.name = name
        self.per_minute = per_minute

    def _key(self, key):
        return f"ratelimit:{self.name}:{key}:{int(time.time() // 60)}"

    def blocked(self, key):
        return int(self.client.get(self._key(key)) or 0) >= self.per_minute

    def check(self, key, cost=1):
        name = self._key(key)
        total = self.client.incrby(name, cost)
        self.client.expire(name, 120)
        if total > self.per_minute:
            self.client.decrby(name, cost)
            raise AppError(429, "rate_limited", "Rate limit exceeded")


class RateLimiters:
    def __init__(self, settings, client=None):
        per_minute = settings.rate_limit_per_minute
        if client is None and settings.redis_url:
            import redis

            client = redis.Redis.from_url(settings.redis_url, socket_timeout=5)

        def make(name, limit):
            return RateLimiter(limit) if client is None else RedisRateLimiter(client, name, limit)

        self.ask = make("ask", per_minute)
        self.upload = make("upload", max(1, per_minute // 6))
        self.poll = make("poll", per_minute * 5)
        self.auth = make("auth", per_minute)


def problem(request, status_code, code, message):
    request_id = getattr(request.state, "request_id", None) if request is not None else None
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "request_id": request_id}},
    )


def client_key(request, settings):
    if settings.trust_proxy:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def check_limits(request, limiter, settings, cost=1):
    limiter.check(client_key(request, settings), cost)


def require_api_key_factory(settings, limiters):
    def require_api_key(request: Request, x_api_key: str | None = Header(default=None)):
        if not settings.api_key:
            return
        key = client_key(request, settings)
        # Only failures are counted, so normal traffic (job polling) is not throttled here.
        if limiters.auth.blocked(key):
            raise AppError(429, "rate_limited", "Too many failed authentication attempts")
        if not hmac.compare_digest((x_api_key or "").encode(), settings.api_key.encode()):
            limiters.auth.check(key)
            raise AppError(401, "unauthorized", "Missing or invalid API key")

    return require_api_key


def security_headers(response, request_id):
    response.headers["X-Request-Id"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; object-src 'none'; frame-ancestors 'none'"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return response


def install(app, settings):
    @app.exception_handler(AppError)
    async def app_error_handler(request, exc):
        return problem(request, exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request, exc):
        first = exc.errors()[0] if exc.errors() else {}
        message = str(first.get("msg") or "Invalid request")
        return problem(request, 422, "validation_error", message)

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request, exc):
        return problem(request, exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request, exc):
        logger.exception("Unhandled error")
        return problem(request, 500, "internal_error", "Internal server error")

    @app.middleware("http")
    async def request_middleware(request, call_next):
        request.state.request_id = uuid.uuid4().hex
        upload_paths = request.url.path.startswith("/api/v1/corpora")
        ask_paths = request.url.path == "/api/v1/ask" or (
            request.url.path.startswith("/api/v1/corpora/") and request.url.path.endswith(("/questions", "/questions/stream", "/batch-questions"))
        )
        if request.method == "POST" and (upload_paths or ask_paths):
            if "chunked" in request.headers.get("transfer-encoding", "").lower():
                return security_headers(
                    problem(request, 411, "length_required", "Chunked request bodies are not accepted; send a Content-Length"),
                    request.state.request_id,
                )
            content_length = request.headers.get("content-length", "")
            limit = settings.max_question_chars * 16 + 65536 if ask_paths else settings.max_total_bytes + 16 * 1024 * 1024
            if request.url.path.endswith("/batch-questions"):
                limit *= 50
            if content_length.isdigit():
                if len(content_length) > 18 or int(content_length) > limit:
                    return security_headers(problem(request, 413, "body_too_large", "Request body too large"), request.state.request_id)
        started = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "%s %s %s %.1fms request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request.state.request_id,
        )
        return security_headers(response, request.state.request_id)
