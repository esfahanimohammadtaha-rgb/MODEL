"""ExamYar local AI API server.

Wraps the existing, verified Single-Strong GNN engine in ``inference_api.py``
(``ExamYarSingleStrong`` loaded once from ``examyar_single_strong_best.pt``)
inside a hardened FastAPI service:

* the checkpoint is loaded exactly once per process, at startup;
* every forward pass runs on one dedicated worker thread (the model is CPU
  only and is not safe to execute concurrently), while HTTP requests are
  accepted concurrently and queued up to a configurable capacity;
* all non-public endpoints require an API key (``X-API-Key`` or
  ``Authorization: Bearer``); the key is never returned by any endpoint;
* management endpoints are not public and the interactive docs are disabled;
* CORS is disabled unless explicit origins are configured.

Run:
    uvicorn api_server:app --host 127.0.0.1 --port 8000
or:
    python api_server.py

Legacy contract kept for the PHP site:
    POST /v1/analyze        -> {"ok": true, "result": {status, prediction, ...}}
    POST /v1/analyze_batch  -> {"ok": true, "results": [...]}
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import secrets
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
from fastapi import Body, Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

APP_DIR = Path(__file__).resolve().parent
SERVICE_NAME = "examyar-ai-api"
API_VERSION = "1.0.0"


def _load_dotenv(path: Path) -> None:
    """Tiny optional .env loader (never overrides real environment variables)."""
    if not path.is_file():
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except Exception:  # a malformed optional .env must never stop the server
        pass


_load_dotenv(APP_DIR / ".env")

RUNTIME_DIR = Path(os.getenv("EXAMYAR_RUNTIME_DIR", str(APP_DIR.parent / "storage" / "runtime")))
KEY_FILE = RUNTIME_DIR / "api_key"


def _resolve_api_key() -> str:
    """Environment first, then the shared runtime key file (created on demand)."""
    key = os.getenv("EXAMYAR_INFERENCE_API_KEY", "").strip()
    if key:
        return key
    try:
        if KEY_FILE.is_file():
            key = KEY_FILE.read_text(encoding="utf-8").strip()
            if key:
                os.environ["EXAMYAR_INFERENCE_API_KEY"] = key
                return key
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        key = secrets.token_urlsafe(32)
        KEY_FILE.write_text(key, encoding="utf-8")
        os.environ["EXAMYAR_INFERENCE_API_KEY"] = key
        return key
    except OSError:
        # Never run an internet-exposed server without authentication.
        raise RuntimeError(
            "EXAMYAR_INFERENCE_API_KEY is not set and the runtime key file could not be created."
        )


API_KEY = _resolve_api_key()

HOST = os.getenv("EXAMYAR_HOST", "0.0.0.0")  # Render injects PORT and expects 0.0.0.0; local still uses EXAMYAR_HOST=127.0.0.1
PORT = int(os.getenv("PORT", os.getenv("EXAMYAR_PORT", "8000")))  # Render sets PORT env var
MAX_PENDING = max(1, int(os.getenv("EXAMYAR_MAX_QUEUE", "4")))
REQUEST_TIMEOUT = float(os.getenv("EXAMYAR_REQUEST_TIMEOUT_SECONDS", "30"))
BATCH_TIMEOUT = float(os.getenv("EXAMYAR_BATCH_TIMEOUT_SECONDS", "180"))
RATE_LIMIT = int(os.getenv("EXAMYAR_RATE_LIMIT_PER_MINUTE", "60"))
RATE_WINDOW = 60.0
MAX_BODY_BYTES = int(os.getenv("EXAMYAR_MAX_BODY_BYTES", str(2 * 1024 * 1024)))
TRUST_PROXY = os.getenv("EXAMYAR_TRUST_PROXY", "1").strip().lower() in ("1", "true", "yes", "on")  # Render sits behind a proxy; default trust on
CORS_ORIGINS = [o.strip() for o in os.getenv("EXAMYAR_CORS_ORIGINS", "").split(",") if o.strip()]
MAX_BATCH_ITEMS = 40
SSL_CERTFILE = os.getenv("EXAMYAR_SSL_CERTFILE", "").strip() or None
SSL_KEYFILE = os.getenv("EXAMYAR_SSL_KEYFILE", "").strip() or None
TORCH_THREADS = max(1, int(os.getenv("EXAMYAR_TORCH_THREADS", "2")))

logging.basicConfig(
    level=os.getenv("EXAMYAR_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)sZ %(levelname)s %(name)s %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("examyar.api")
# Log timestamps in UTC to keep server logs unambiguous.
logging.Formatter.converter = time.gmtime


# --------------------------------------------------------------------------
# State / metrics
# --------------------------------------------------------------------------
class EngineState:
    def __init__(self) -> None:
        self.ia: Any = None
        self.ready = False
        self.load_error: str | None = None
        self.load_seconds = 0.0
        self.warmup_ms: float | None = None
        self.info: dict[str, Any] = {}
        self.started_at = time.time()


class Metrics:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.pending = 0  # running + queued model jobs
        self.running = 0
        self.completed = 0
        self.errors = 0
        self.timeouts = 0
        self.rejected_busy = 0
        self.rate_limited = 0
        self.auth_failed = 0
        self.http_requests = 0
        self.latencies_ms: deque[float] = deque(maxlen=200)
        self.queue_ms: deque[float] = deque(maxlen=200)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            lat = sorted(self.latencies_ms)
            q = sorted(self.queue_ms)
            p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else 0.0
            return {
                "pending": self.pending,
                "running": self.running,
                "waiting": max(0, self.pending - self.running),
                "capacity": MAX_PENDING,
                "completed": self.completed,
                "errors": self.errors,
                "timeouts": self.timeouts,
                "rejected_busy": self.rejected_busy,
                "rate_limited": self.rate_limited,
                "auth_failed": self.auth_failed,
                "http_requests": self.http_requests,
                "avg_inference_ms": round(sum(lat) / len(lat), 2) if lat else 0.0,
                "p95_inference_ms": round(p95, 2),
                "avg_queue_ms": round(sum(q) / len(q), 2) if q else 0.0,
            }


class RateLimiter:
    """Per-client sliding-window limiter. Disabled when limit <= 0."""

    def __init__(self, limit: int, window: float) -> None:
        self.limit = limit
        self.window = window
        self.hits: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, int]:
        if self.limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self.window
        with self.lock:
            if len(self.hits) > 5000:  # opportunistic cleanup of idle clients
                for k in [k for k, d in self.hits.items() if not d or d[-1] < cutoff]:
                    self.hits.pop(k, None)
            dq = self.hits[key]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.limit:
                retry = max(1, int(self.window - (now - dq[0])) + 1)
                return False, retry
            dq.append(now)
            return True, 0


state = EngineState()
metrics = Metrics()
rate_limiter = RateLimiter(RATE_LIMIT, RATE_WINDOW)
executor: ThreadPoolExecutor | None = None
_event_loop: asyncio.AbstractEventLoop | None = None
_process = psutil.Process(os.getpid())


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------
class CapacityError(Exception):
    pass


class InferenceTimeout(Exception):
    def __init__(self, timeout: float) -> None:
        super().__init__(f"inference exceeded {timeout:.1f}s")
        self.timeout = timeout


def _api_error(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message}, headers=headers)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------
# Engine loading (exactly once, at startup)
# --------------------------------------------------------------------------
def _load_engine() -> None:
    t0 = time.perf_counter()
    try:
        sys.path.insert(0, str(APP_DIR))
        import torch
        # Keep the CPU footprint predictable on a laptop: the model runs on a
        # single worker thread and PyTorch uses a small, bounded thread pool.
        torch.set_num_threads(TORCH_THREADS)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        import inference_api as ia

        ckpt = APP_DIR / ia.CONFIG["checkpoint"]
        sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        params = int(sum(p.numel() for p in ia.model.parameters()))
        state.ia = ia
        state.info = {
            "name": "ExamYarSingleStrong",
            "role": "two-gate GNN proof verifier (process validity + goal completion)",
            "parameters": params,
            "checkpoint": ckpt.name,
            "checkpoint_bytes": ckpt.stat().st_size,
            "checkpoint_sha256": sha,
            "layers": int(ia.LAYERS),
            "hidden": int(ia.HIDDEN),
            "max_proof_nodes": int(ia.MAX_PROOF_NODES),
            "max_geom_nodes": int(ia.MAX_GEOM_NODES),
            "neural_threshold": float(ia.NEURAL_THRESHOLD),
            "certificate_override": bool(ia.CERTIFICATE_OVERRIDE_ENABLED),
            "device": "cpu",
            "torch_version": torch.__version__,
            "cpu_threads": int(torch.get_num_threads()),
        }
        # Warm-up is startup work (allocates one-time buffers) and is not part of request latency.
        tw = time.perf_counter()
        ia._proof_scores({"question_features": {}, "diagram": {}}, {"groups": [], "inferences": []})
        state.warmup_ms = round((time.perf_counter() - tw) * 1000.0, 2)
        state.load_seconds = round(time.perf_counter() - t0, 3)
        state.ready = True
        logger.info(
            "model_loaded architecture=%s params=%d checkpoint=%s sha256=%s load_s=%.3f warmup_ms=%.2f",
            state.info["name"], params, ckpt.name, sha[:16], state.load_seconds, state.warmup_ms,
        )
    except Exception as exc:  # pragma: no cover - startup failure path
        state.load_error = f"{type(exc).__name__}: {exc}"
        state.ready = False
        logger.exception("model_load_failed")
        raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    global executor, _event_loop
    _event_loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gnn-infer")
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(
        "startup service=%s version=%s host=%s port=%s runtime_dir=%s queue_capacity=%s "
        "request_timeout=%ss batch_timeout=%ss rate_limit=%s/min trust_proxy=%s cors_origins=%d",
        SERVICE_NAME, API_VERSION, HOST, PORT, RUNTIME_DIR, MAX_PENDING,
        REQUEST_TIMEOUT, BATCH_TIMEOUT, RATE_LIMIT, TRUST_PROXY, len(CORS_ORIGINS),
    )
    try:
        await _event_loop.run_in_executor(None, _load_engine)
    except Exception:
        # Let the process exit with a non-zero code; the supervisor will retry with backoff.
        raise
    try:
        yield
    finally:
        state.ready = False
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        logger.info("shutdown complete http_requests=%s", metrics.snapshot()["http_requests"])


# --------------------------------------------------------------------------
# Application, middleware, handlers
# --------------------------------------------------------------------------
app = FastAPI(
    title="ExamYar Local AI API",
    version=API_VERSION,
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

# CORS is opt-in: the website backend calls this API server-to-server, so no
# browser origin is allowed unless the operator explicitly configures one.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "Authorization"],
    max_age=600,
)


def _client_key(request: Request) -> str:
    if TRUST_PROXY:
        cf = request.headers.get("cf-connecting-ip", "").strip()
        if cf:
            return cf
    return request.client.host if request.client else "unknown"


@app.middleware("http")
async def request_guard(request: Request, call_next):
    rid = uuid.uuid4().hex[:12]
    request.state.request_id = rid
    t0 = time.perf_counter()
    path = request.url.path
    with metrics.lock:
        metrics.http_requests += 1

    # 1) Body size ceiling (oversized JSON is rejected before it is parsed).
    try:
        declared = int(request.headers.get("content-length", "0") or 0)
    except ValueError:
        declared = 0
    if declared > MAX_BODY_BYTES:
        logger.warning("request_too_large rid=%s path=%s bytes=%s", rid, path, declared)
        return JSONResponse(
            status_code=413,
            content={"ok": False, "error": {"code": "payload_too_large", "message": "request body is too large"},
                     "request_id": rid},
            headers={"X-Request-ID": rid},
        )

    # 2) Per-client rate limit for API paths (health checks stay cheap and exempt).
    if path.startswith("/api/") or path.startswith("/v1/"):
        if request.method == "OPTIONS":
            allowed, retry = True, 0
        else:
            allowed, retry = rate_limiter.check(_client_key(request))
        if not allowed:
            with metrics.lock:
                metrics.rate_limited += 1
            logger.warning("rate_limited rid=%s path=%s", rid, path)
            return JSONResponse(
                status_code=429,
                content={"ok": False, "error": {"code": "rate_limited", "message": "too many requests, slow down"},
                         "request_id": rid},
                headers={"X-Request-ID": rid, "Retry-After": str(retry)},
            )

    try:
        response = await call_next(request)
    except Exception:  # last-resort guard; handlers below normally catch errors
        logger.exception("unhandled_error rid=%s path=%s", rid, path)
        response = JSONResponse(
            status_code=500,
            content={"ok": False, "error": {"code": "internal_error", "message": "internal server error"},
                     "request_id": rid},
        )
    response.headers["X-Request-ID"] = rid
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info("http rid=%s method=%s path=%s status=%s ms=%.1f", rid, request.method, path,
                response.status_code, elapsed_ms)
    return response


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, dict) else {"code": "error", "message": str(exc.detail)}
    content = {
        "ok": False,
        "error": {"code": detail.get("code", "error"), "message": detail.get("message", "request failed")},
        "request_id": getattr(request.state, "request_id", None),
    }
    headers = dict(exc.headers or {})
    if exc.status_code == 401 and "WWW-Authenticate" not in headers:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse(status_code=exc.status_code, content=content, headers=headers)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    # Never echo raw input values back to the client.
    details = []
    for err in exc.errors()[:20]:
        details.append({"loc": [str(x) for x in err.get("loc", [])], "type": str(err.get("type", "invalid")),
                        "message": str(err.get("msg", "invalid value"))[:200]})
    return JSONResponse(
        status_code=422,
        content={"ok": False,
                 "error": {"code": "validation_error", "message": "invalid request body", "details": details},
                 "request_id": getattr(request.state, "request_id", None)},
    )


# --------------------------------------------------------------------------
# Authentication
# --------------------------------------------------------------------------
def require_auth(request: Request) -> None:
    provided = request.headers.get("x-api-key", "")
    if not provided:
        authz = request.headers.get("authorization", "")
        if authz.lower().startswith("bearer "):
            provided = authz[7:].strip()
    if not provided or not hmac.compare_digest(provided.encode("utf-8"), API_KEY.encode("utf-8")):
        with metrics.lock:
            metrics.auth_failed += 1
        raise _api_error(401, "unauthorized", "missing or invalid API key")


# --------------------------------------------------------------------------
# Bounded inference queue (one worker thread, queued HTTP requests)
# --------------------------------------------------------------------------
async def run_job(fn, timeout: float):
    """Run ``fn`` on the single GNN worker thread.

    Returns ``(value, queue_ms, compute_ms)``. ``queue_ms`` is the time spent
    waiting for the worker, ``compute_ms`` is the actual processing time.
    """
    global _event_loop
    if executor is None or not state.ready or state.ia is None:
        raise _api_error(503, "not_ready", "model is not ready")
    with metrics.lock:
        if metrics.pending >= MAX_PENDING:
            metrics.rejected_busy += 1
            raise _api_error(429, "busy", "inference queue is full, retry shortly", {"Retry-After": "2"})
        metrics.pending += 1

    loop = asyncio.get_running_loop()
    marks: dict[str, float] = {}
    t_submit = time.perf_counter()

    def tracked():
        marks["started"] = time.perf_counter()
        with metrics.lock:
            metrics.running += 1
        try:
            return fn()
        finally:
            with metrics.lock:
                metrics.running -= 1
                metrics.pending -= 1
                compute_ms = (time.perf_counter() - marks["started"]) * 1000.0
                metrics.latencies_ms.append(compute_ms)
                if "started" in marks:
                    metrics.queue_ms.append((marks["started"] - t_submit) * 1000.0)

    try:
        future = loop.run_in_executor(executor, tracked)
    except Exception:
        with metrics.lock:
            metrics.pending -= 1
        raise
    try:
        value = await asyncio.wait_for(asyncio.shield(future), timeout=timeout)
    except asyncio.TimeoutError:
        with metrics.lock:
            metrics.timeouts += 1
        # The worker thread cannot be interrupted; it finishes its current forward pass
        # and releases its slot. The client gets a deterministic timeout instead.
        future.add_done_callback(lambda f: f.cancelled() or f.exception())
        raise InferenceTimeout(timeout)
    except Exception:
        with metrics.lock:
            metrics.errors += 1
        raise
    ended = time.perf_counter()
    with metrics.lock:
        metrics.completed += 1
    started = marks.get("started", ended)
    return value, round((started - t_submit) * 1000.0, 2), round((ended - started) * 1000.0, 2)


# --------------------------------------------------------------------------
# Request models
# --------------------------------------------------------------------------
class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    question: dict[str, Any] = Field(description="Question object (question_features, diagram, ...)")
    proof_dag: dict[str, Any] = Field(description="Proof DAG (groups, inferences)")
    include_diagnostics: bool = False


class BatchItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    question: dict[str, Any]
    proof_dag: dict[str, Any]


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    items: list[BatchItem] = Field(min_length=1, max_length=MAX_BATCH_ITEMS)
    include_diagnostics: bool = False


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message: str | None = Field(default=None, max_length=8000)
    question: dict[str, Any] | None = None
    proof_dag: dict[str, Any] | None = None
    stream: bool = False
    include_diagnostics: bool = False

    @model_validator(mode="after")
    def _validate_shape(self):
        has_message = bool((self.message or "").strip())
        has_any_structured = self.question is not None or self.proof_dag is not None
        if not has_message and not has_any_structured:
            raise ValueError("message or question+proof_dag is required")
        if (self.question is None) != (self.proof_dag is None):
            raise ValueError("question and proof_dag must be provided together")
        return self


# --------------------------------------------------------------------------
# Engine wrappers (run inside the single worker thread)
# --------------------------------------------------------------------------
def _public_result(ia, question: dict[str, Any], proof_dag: dict[str, Any],
                   include_diagnostics: bool = False) -> dict[str, Any]:
    """Exact same decision path as inference_api._public(), with optional diagnostics."""
    p, g = ia._proof_scores(question, proof_dag)
    detail = ia.final_decision_detailed(question, proof_dag, p, g, ia.TRUSTED_BLOCKERS)
    verdict = bool(detail["prediction"])
    if verdict:
        row: dict[str, Any] = {"status": "ok", "prediction": True, "error_type": "none",
                               "first_invalid_step": None, "message_fa": ""}
    else:
        row = {"status": "ok", "prediction": False,
               "error_type": detail.get("error_type", "invalid_reasoning"),
               "first_invalid_step": detail.get("first_invalid_step"),
               "message_fa": detail.get("message_fa", "")}
    if include_diagnostics:
        full = ia.final_decision(question, proof_dag, p, g, ia.TRUSTED_BLOCKERS, include_diagnostics=True)
        d = full["diagnostics"]
        row["diagnostics"] = {
            "process_probability": round(float(p), 6),
            "goal_probability": round(float(g), 6),
            "neural_process_threshold": float(d["neural_process_threshold"]),
            "process_validity": bool(full["process_validity"]),
            "goal_completion": bool(full["goal_completion"]),
            "symbolic_certified": bool(d["symbolic_certified"]),
            "certificate_override_used": bool(d["certificate_override_used"]),
            "block_hits": list(d["block_hits"]),
            "ignore_hits": list(d["ignore_hits"]),
            "rejection_reason": d["rejection_reason"],
        }
    return row


def _predict_job(ia, question: dict[str, Any], proof_dag: dict[str, Any], include_diagnostics: bool):
    return _public_result(ia, question, proof_dag, include_diagnostics)


def _batch_job(ia, items: list[BatchItem], include_diagnostics: bool):
    return [_public_result(ia, it.question, it.proof_dag, include_diagnostics) for it in items]


def _chat_reply(ia, question: dict[str, Any] | None, proof_dag: dict[str, Any] | None,
                include_diagnostics: bool) -> dict[str, Any]:
    if question is not None and proof_dag is not None:
        row = _public_result(ia, question, proof_dag, include_diagnostics)
        if row["prediction"]:
            answer = ("Ù†ØªÛŒØ¬Ù‡Ù” Ø¨Ø±Ø±Ø³ÛŒ Ø§Ø«Ø¨Ø§Øª: Ø¯Ø±Ø³Øª (True). Ù…Ø¯Ù„ GNN Ù…Ø­Ù„ÛŒ Ùˆ Ù…Ù…ÛŒØ²ÛŒ Ù†Ù…Ø§Ø¯ÛŒÙ†ØŒ Ø§ÛŒÙ† Ø§Ø«Ø¨Ø§Øª Ø±Ø§ ØªØ£ÛŒÛŒØ¯ Ú©Ø±Ø¯Ù†Ø¯.")
        else:
            answer = "Ù†ØªÛŒØ¬Ù‡Ù” Ø¨Ø±Ø±Ø³ÛŒ Ø§Ø«Ø¨Ø§Øª: Ù†Ø§Ø¯Ø±Ø³Øª (False)."
            if row.get("message_fa"):
                answer += " " + str(row["message_fa"])
            if row.get("first_invalid_step"):
                answer += f" (Ú¯Ø§Ù… Ù…Ø´Ú©Ù„â€ŒØ¯Ø§Ø±: {row['first_invalid_step']})"
        reply: dict[str, Any] = {
            "kind": "proof_verdict",
            "answer": answer,
            "verdict": bool(row["prediction"]),
            "error_type": row["error_type"],
            "first_invalid_step": row["first_invalid_step"],
            "message_fa": row["message_fa"],
            "model": "ExamYarSingleStrong (GNN proof verifier)",
        }
        if include_diagnostics and "diagnostics" in row:
            reply["diagnostics"] = row["diagnostics"]
        return reply
    # Honest capability notice: the deployed model is a GNN classifier, not a text generator.
    return {
        "kind": "capability_notice",
        "answer": ("Ù…Ø¯Ù„ Ù…Ø³ØªÙ‚Ø± Ø±ÙˆÛŒ Ø§ÛŒÙ† Ø³Ø±ÙˆØ± ÛŒÚ© Ø´Ø¨Ú©Ù‡Ù” Ø¹ØµØ¨ÛŒ Ú¯Ø±Ø§ÙÛŒ (GNN) Ø¨Ø±Ø§ÛŒ Ø¨Ø±Ø±Ø³ÛŒ Ø§Ø«Ø¨Ø§Øªâ€ŒÙ‡Ø§ÛŒ Ù‡Ù†Ø¯Ø³ÛŒ Ø§Ø³Øª Ùˆ "
                   "Ø®Ø±ÙˆØ¬ÛŒ Ø¢Ù† Ø­Ú©Ù… Ø¯Ø±Ø³Øª/Ù†Ø§Ø¯Ø±Ø³Øª (Boolean) Ù‡Ù…Ø±Ø§Ù‡ Ø¨Ø§ ØªØ´Ø®ÛŒØµ Ú¯Ø§Ù… Ø®Ø·Ø§Ø³ØªØ› Ø§ÛŒÙ† Ù…Ø¯Ù„ ØªÙˆÙ„ÛŒØ¯Ú©Ù†Ù†Ø¯Ù‡Ù” "
                   "Ù…ØªÙ† Ø¢Ø²Ø§Ø¯ Ù†ÛŒØ³Øª. Ø¨Ø±Ø§ÛŒ Ø¯Ø±ÛŒØ§ÙØª Ù¾Ø§Ø³Ø® ÙˆØ§Ù‚Ø¹ÛŒ Ù…Ø¯Ù„ØŒ ÙÛŒÙ„Ø¯Ù‡Ø§ÛŒ Ø³Ø§Ø®ØªØ§Ø±ÛŒØ§ÙØªÙ‡Ù” question Ùˆ proof_dag "
                   "Ø±Ø§ Ù‡Ù…Ø±Ø§Ù‡ Ø¯Ø±Ø®ÙˆØ§Ø³Øª Ø¨ÙØ±Ø³ØªÛŒØ¯ ÛŒØ§ Ù‡Ù…Ø§Ù† JSON Ø±Ø§ Ø¯Ø± Ù¾ÛŒØ§Ù… Ù‚Ø±Ø§Ø± Ø¯Ù‡ÛŒØ¯."),
        "verdict": None,
        "error_type": None,
        "first_invalid_step": None,
        "message_fa": "",
        "model": "ExamYarSingleStrong (GNN proof verifier)",
    }


def _structured_from_message(req: ChatRequest) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if req.question is not None and req.proof_dag is not None:
        return req.question, req.proof_dag
    msg = (req.message or "").strip()
    if msg.startswith("{") and msg.endswith("}"):
        try:
            obj = json.loads(msg)
        except Exception:
            return None, None
        if isinstance(obj, dict):
            q = obj.get("question")
            d = obj.get("proof_dag") or obj.get("dataset_proof")
            if isinstance(q, dict) and isinstance(d, dict):
                return q, d
    return None, None


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


# --------------------------------------------------------------------------
# Public endpoints
# --------------------------------------------------------------------------
@app.get("/")
async def root():
    return {"ok": True, "service": SERVICE_NAME, "version": API_VERSION, "health": "/health"}


@app.get("/health")
async def health():
    # Public liveness/readiness probe: no model details, paths, thresholds or secrets.
    return {
        "ok": bool(state.ready),
        "service": SERVICE_NAME,
        "version": API_VERSION,
        "status": "ready" if state.ready else "loading",
        "inference_ready": bool(state.ready),
        "uptime_seconds": round(time.time() - state.started_at, 1),
    }


# --------------------------------------------------------------------------
# Authenticated endpoints
# --------------------------------------------------------------------------
@app.get("/api/status", dependencies=[Depends(require_auth)])
async def api_status():
    mem = _process.memory_info()
    try:
        sys_mem = psutil.virtual_memory()
        system = {"total_mb": round(sys_mem.total / 1048576, 1),
                  "available_mb": round(sys_mem.available / 1048576, 1),
                  "used_percent": sys_mem.percent}
    except Exception:
        system = {}
    try:
        cpu_proc = round(_process.cpu_percent(interval=None), 1)
        cpu_sys = round(psutil.cpu_percent(interval=None), 1)
    except Exception:
        cpu_proc, cpu_sys = None, None
    snap = metrics.snapshot()
    return {
        "ok": True,
        "service": SERVICE_NAME,
        "version": API_VERSION,
        "time_utc": _utc_now(),
        "uptime_seconds": round(time.time() - state.started_at, 1),
        "inference_ready": bool(state.ready),
        "model": {**state.info, "load_seconds": state.load_seconds, "warmup_ms": state.warmup_ms},
        "queue": snap,
        "memory": {
            "process_rss_mb": round(mem.rss / 1048576, 1),
            "process_rss_peak_mb": round(getattr(mem, "peak_wset", mem.rss) / 1048576, 1),
            "system": system,
        },
        "cpu": {"process_percent": cpu_proc, "system_percent": cpu_sys},
        "limits": {
            "max_pending_jobs": MAX_PENDING,
            "request_timeout_seconds": REQUEST_TIMEOUT,
            "batch_timeout_seconds": BATCH_TIMEOUT,
            "rate_limit_per_minute": RATE_LIMIT,
            "max_body_bytes": MAX_BODY_BYTES,
            "max_batch_items": MAX_BATCH_ITEMS,
        },
        "security": {"api_key_required": True, "cors_allowed_origins": len(CORS_ORIGINS),
                     "interactive_docs": False, "trust_proxy_headers": TRUST_PROXY},
    }


@app.post("/api/predict", dependencies=[Depends(require_auth)])
async def api_predict(req: PredictRequest, request: Request):
    rid = getattr(request.state, "request_id", None)
    t0 = time.perf_counter()
    try:
        row, queue_ms, compute_ms = await run_job(
            lambda: _predict_job(state.ia, req.question, req.proof_dag, req.include_diagnostics),
            REQUEST_TIMEOUT,
        )
    except InferenceTimeout as exc:
        raise _api_error(504, "timeout", f"inference did not finish within {exc.timeout:.0f}s")
    except HTTPException:
        raise
    except Exception:
        logger.exception("predict_failed rid=%s", rid)
        raise _api_error(500, "inference_error", "inference failed")
    return {
        "ok": True,
        "request_id": rid,
        "result": row,
        "timing": {"queue_ms": queue_ms, "inference_ms": compute_ms,
                   "total_ms": round((time.perf_counter() - t0) * 1000.0, 2)},
    }


@app.post("/api/chat", dependencies=[Depends(require_auth)])
async def api_chat(req: ChatRequest, request: Request):
    rid = getattr(request.state, "request_id", None)
    question, proof_dag = _structured_from_message(req)
    stream = bool(req.stream) or ("text/event-stream" in request.headers.get("accept", "").lower())
    include_diag = bool(req.include_diagnostics)

    if stream:
        async def event_stream():
            yield _sse("status", {"stage": "received", "request_id": rid})
            if question is None:
                reply = _chat_reply(state.ia, None, None, include_diag)
                yield _sse("result", {"ok": True, "request_id": rid, "reply": reply})
                yield _sse("done", {"ok": True, "request_id": rid})
                return
            yield _sse("status", {"stage": "queued", "request_id": rid})
            try:
                reply, queue_ms, compute_ms = await run_job(
                    lambda: _chat_reply(state.ia, question, proof_dag, include_diag), REQUEST_TIMEOUT)
            except InferenceTimeout as exc:
                yield _sse("error", {"ok": False, "code": "timeout",
                                     "message": f"inference did not finish within {exc.timeout:.0f}s",
                                     "request_id": rid})
            except HTTPException as exc:
                detail = exc.detail if isinstance(exc.detail, dict) else {"code": "error", "message": str(exc.detail)}
                yield _sse("error", {"ok": False, "code": detail.get("code", "error"),
                                     "message": detail.get("message", "request failed"), "request_id": rid})
            except Exception:
                logger.exception("chat_stream_failed rid=%s", rid)
                yield _sse("error", {"ok": False, "code": "inference_error", "message": "inference failed",
                                     "request_id": rid})
            else:
                yield _sse("result", {"ok": True, "request_id": rid, "reply": reply,
                                      "timing": {"queue_ms": queue_ms, "inference_ms": compute_ms}})
            yield _sse("done", {"ok": True, "request_id": rid})

        return StreamingResponse(event_stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no",
                                          "X-Request-ID": str(rid)})

    if question is None:
        return {"ok": True, "request_id": rid, "reply": _chat_reply(state.ia, None, None, include_diag),
                "timing": {"queue_ms": 0.0, "inference_ms": 0.0, "total_ms": 0.0}}
    t0 = time.perf_counter()
    try:
        reply, queue_ms, compute_ms = await run_job(
            lambda: _chat_reply(state.ia, question, proof_dag, include_diag), REQUEST_TIMEOUT)
    except InferenceTimeout as exc:
        raise _api_error(504, "timeout", f"inference did not finish within {exc.timeout:.0f}s")
    except HTTPException:
        raise
    except Exception:
        logger.exception("chat_failed rid=%s", rid)
        raise _api_error(500, "inference_error", "inference failed")
    return {"ok": True, "request_id": rid, "reply": reply,
            "timing": {"queue_ms": queue_ms, "inference_ms": compute_ms,
                       "total_ms": round((time.perf_counter() - t0) * 1000.0, 2)}}


# --------------------------------------------------------------------------
# Legacy endpoints used by the PHP website (exact contract preserved)
# --------------------------------------------------------------------------
@app.post("/v1/analyze", dependencies=[Depends(require_auth)])
async def v1_analyze(payload: dict = Body(...), request: Request = None):
    q, d = payload.get("question"), payload.get("proof_dag")
    if not isinstance(q, dict) or not isinstance(d, dict):
        raise _api_error(422, "validation_error", "question and proof_dag must be objects")
    include_diag = bool(payload.get("include_diagnostics", False))
    rid = getattr(request.state, "request_id", None) if request is not None else None
    try:
        row, queue_ms, compute_ms = await run_job(lambda: _predict_job(state.ia, q, d, include_diag),
                                                  REQUEST_TIMEOUT)
    except InferenceTimeout as exc:
        raise _api_error(504, "timeout", f"inference did not finish within {exc.timeout:.0f}s")
    except HTTPException:
        raise
    except Exception:
        logger.exception("v1_analyze_failed rid=%s", rid)
        raise _api_error(500, "inference_error", "inference failed")
    row["timing"] = {"total_inference_ms": compute_ms, "queue_ms": queue_ms}
    return {"ok": True, "result": row}


@app.post("/v1/analyze_batch", dependencies=[Depends(require_auth)])
async def v1_analyze_batch(payload: dict = Body(...), request: Request = None):
    items = payload.get("items")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_BATCH_ITEMS:
        raise _api_error(422, "validation_error", f"items must contain 1..{MAX_BATCH_ITEMS} proofs")
    parsed: list[BatchItem] = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("question"), dict) \
                or not isinstance(item.get("proof_dag"), dict):
            raise _api_error(422, "validation_error", "each item needs question and proof_dag")
        parsed.append(BatchItem(question=item["question"], proof_dag=item["proof_dag"]))
    include_diag = bool(payload.get("include_diagnostics", False))
    rid = getattr(request.state, "request_id", None) if request is not None else None
    try:
        rows, queue_ms, compute_ms = await run_job(
            lambda: _batch_job(state.ia, parsed, include_diag), BATCH_TIMEOUT)
    except InferenceTimeout as exc:
        raise _api_error(504, "timeout", f"batch did not finish within {exc.timeout:.0f}s")
    except HTTPException:
        raise
    except Exception:
        logger.exception("v1_analyze_batch_failed rid=%s", rid)
        raise _api_error(500, "inference_error", "inference failed")
    timing = {"total_inference_ms": round(compute_ms, 2), "queue_ms": queue_ms, "items": len(rows)}
    for row in rows:
        row["timing"] = timing
    return {"ok": True, "results": rows, "timing": timing}


if __name__ == "__main__":
    import uvicorn

    _kwargs: dict[str, Any] = {
        "host": HOST,
        "port": int(os.getenv("PORT", PORT)),
        "log_level": os.getenv("EXAMYAR_UVICORN_LOG_LEVEL", "info"),
        "access_log": True,
        "proxy_headers": TRUST_PROXY,
    }
    if TRUST_PROXY:
        _kwargs["forwarded_allow_ips"] = "0.0.0.0/0"  # Render injects proxy headers
    if SSL_CERTFILE and SSL_KEYFILE:
        _kwargs["ssl_certfile"] = SSL_CERTFILE
        _kwargs["ssl_keyfile"] = SSL_KEYFILE
    uvicorn.run(app, **_kwargs)




