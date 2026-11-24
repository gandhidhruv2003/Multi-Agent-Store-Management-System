import contextvars
import functools
import inspect
import json
import logging
import re
import sys
import threading
import time
import uuid
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from concurrent_log_handler import ConcurrentRotatingFileHandler
from config import ADMIN_API_KEY, DB_ECHO, GROQ_API_KEY, JWT_SECRET, LANGSMITH_API_KEY, LOG_BACKUPS, LOG_CONSOLE, LOG_DIR, LOG_LEVEL, LOG_MAX_MB, PAYMENT_WEBHOOK_SECRET

_dir = Path(LOG_DIR)
LOG_PATH = _dir if _dir.is_absolute() else Path(__file__).resolve().parent / _dir
LOG_NAME = "multi-agent-store-management.log"
IST = timezone(timedelta(hours=5, minutes=30))           # folders and timestamps use India time. change this one line to switch

def _today() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d")

def log_file(day: str | None = None) -> Path:
    """<LOG_DIR>/<YYYY-MM-DD>/multi-agent-store-management.log"""
    return LOG_PATH / (day or _today()) / LOG_NAME

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

def new_request_id() -> str:
    return uuid.uuid4().hex[:12]

_PATTERNS = [
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+"), r"\1***"),
    (re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*"), "***jwt***"),
    (re.compile(r"\bgsk_[A-Za-z0-9]{10,}"), "***groq-key***"),
    (re.compile(r"\blsv2_[A-Za-z0-9_]{10,}"), "***langsmith-key***"),
    (re.compile(r"(?i)\b(x-admin-key|x-signature|authorization|api[_-]?key|password|passwd|secret|token)\b(['\"]?\s*[:=]\s*['\"]?)([^\s'\",;&}]+)"), r"\1\2***"),
    (re.compile(r"(?<=://)([^/\s:@]*):([^@\s/]+)@"), r"\1:***@"),
]
_SECRETS = [s for s in (JWT_SECRET, ADMIN_API_KEY, PAYMENT_WEBHOOK_SECRET, GROQ_API_KEY, LANGSMITH_API_KEY) if len(s) >= 8]

def redact(text: str) -> str:
    for s in _SECRETS:
        text = text.replace(s, "***")
    for rx, sub in _PATTERNS:
        text = rx.sub(sub, text)
    return text

class _Formatter(logging.Formatter):
    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        d = datetime.fromtimestamp(record.created, IST)
        return f"{d:%Y-%m-%dT%H:%M:%S}.{d.microsecond // 1000:03d}{d:%z}"

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))
class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True

def build_handler(path: Path, max_bytes: int, backups: int, level: int = logging.NOTSET) -> logging.Handler:
    """rotating file handler that several processes (uvicorn workers) can share"""
    h = ConcurrentRotatingFileHandler(str(path), maxBytes=max_bytes, backupCount=backups, encoding="utf-8")
    h.setLevel(level)
    return h

class DailyFolderHandler(logging.Handler):
    """writes to <LOG_DIR>/<date>/multi-agent-store-management.log and moves to the next date folder at midnight by itself"""
    def __init__(self, max_bytes: int, backups: int, level: int = logging.NOTSET):
        super().__init__(level)
        self.max_bytes, self.backups = max_bytes, backups
        self._day: str | None = None
        self._inner: logging.Handler | None = None

    def emit(self, record: logging.LogRecord) -> None:
        try:
            day = _today()
            if day != self._day or self._inner is None:
                if self._inner:
                    self._inner.close()
                path = log_file(day)
                path.parent.mkdir(parents=True, exist_ok=True)
                self._inner = build_handler(path, self.max_bytes, self.backups)
                self._inner.setFormatter(self.formatter)
                self._day = day
            self._inner.emit(record)
        except Exception:
            self.handleError(record)

    def close(self) -> None:
        if self._inner:
            self._inner.close()
        super().close()

_done = False
_lock = threading.Lock()

def setup() -> None:
    global _done
    with _lock:
        if _done:
            return
        level = getattr(logging, LOG_LEVEL, None)
        if not isinstance(level, int):
            raise RuntimeError(f"LOG_LEVEL must be DEBUG, INFO, WARNING or ERROR, got {LOG_LEVEL!r}")
        LOG_PATH.mkdir(parents=True, exist_ok=True)
        fmt = _Formatter("%(asctime)s | %(levelname)-7s | %(request_id)s | %(name)s | %(message)s")
        max_bytes = int(LOG_MAX_MB * 1024 * 1024)
        handlers: list[logging.Handler] = [DailyFolderHandler(max_bytes, LOG_BACKUPS)]
        if LOG_CONSOLE:
            handlers.append(logging.StreamHandler(sys.stderr))
        root = logging.getLogger()
        for h in list(root.handlers):
            root.removeHandler(h)
        root.setLevel(level)
        for h in handlers:
            h.setFormatter(fmt)
            h.addFilter(_RequestIdFilter())
            root.addHandler(h)
        for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "uvicorn.asgi"):
            lg = logging.getLogger(name)
            lg.handlers.clear()
            lg.propagate = True
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
        for name in ("httpx", "httpcore", "urllib3", "asyncio", "multipart", "hpack", "asyncpg", "aiosqlite", "langsmith", "groq", "langchain_core", "langchain_groq", "langgraph", "openai"):
            logging.getLogger(name).setLevel(logging.WARNING)
        logging.getLogger("sqlalchemy.engine").setLevel(logging.INFO if DB_ECHO else logging.WARNING)
        logging.captureWarnings(True)

        def _crash(exc_type, exc, tb):
            logging.getLogger("uncaught").critical("uncaught exception", exc_info=(exc_type, exc, tb))
            sys.__excepthook__(exc_type, exc, tb)
        sys.excepthook = _crash
        threading.excepthook = lambda a: logging.getLogger("uncaught").critical(
            "uncaught exception in thread", exc_info=(a.exc_type, a.exc_value, a.exc_traceback))
        _done = True

def get_logger(name: str) -> logging.Logger:
    setup()
    return logging.getLogger(name)

def _fmt(v) -> str:
    s = str(v)
    return json.dumps(s) if (not s or " " in s or "=" in s or '"' in s) else s

def audit(event: str, level: int = logging.INFO, **fields) -> None:
    get_logger("audit").log(level, "%s %s", event, " ".join(f"{k}={_fmt(v)}" for k, v in fields.items()))

def audited(event: str, fields, warn_if=None, skip_if=None):
    def deco(fn):
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        async def wrapper(*args, **kw):
            result = await fn(*args, **kw)
            try:
                if not (skip_if and skip_if(result)):
                    bound = sig.bind(*args, **kw)
                    bound.apply_defaults()
                    audit(event, logging.WARNING if (warn_if and warn_if(result)) else logging.INFO, **fields(bound.arguments, result))
            except Exception:
                logging.getLogger("audit").exception("could not write audit line for %s", event)
            return result
        return wrapper
    return deco
