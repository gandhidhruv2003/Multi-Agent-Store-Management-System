import functools
import hashlib
import json
import time
from typing import Any, Awaitable, Callable
import redis.asyncio as redis
from redis.exceptions import RedisError
from config import IDEMPOTENCY_TTL_S, REDIS_RETRY_S, REDIS_TIMEOUT_S, REDIS_URL
from logger import get_logger

log = get_logger(__name__)

r = redis.from_url(REDIS_URL, decode_responses=True, socket_connect_timeout=REDIS_TIMEOUT_S, socket_timeout=REDIS_TIMEOUT_S)
ERR = (RedisError, OSError)

_down_until = 0.0

def redis_ok() -> bool:
    return time.monotonic() >= _down_until

def mark_down() -> None:
    global _down_until
    if redis_ok():
        log.warning("redis unreachable: skipping it for %ss, sessions use memory meanwhile (single process only)", REDIS_RETRY_S)
    _down_until = time.monotonic() + REDIS_RETRY_S

def mark_up() -> None:
    global _down_until
    _down_until = 0.0

async def get_json(key: str) -> Any | None:
    v = await r.get(key)
    return json.loads(v) if v else None

async def set_json(key: str, val: Any, ttl: int) -> None:
    await r.set(key, json.dumps(val, default=str), ex=ttl)

def cached(prefix: str, ttl: int):
    def deco(fn: Callable[..., Awaitable[Any]]):
        @functools.wraps(fn)
        async def wrap(*a, **kw):
            if not redis_ok():
                return await fn(*a, **kw)
            raw = json.dumps([a, kw], default=str, sort_keys=True)
            key = f"{prefix}:{hashlib.sha1(raw.encode()).hexdigest()}"
            try:
                hit = await get_json(key)
            except ERR:
                mark_down()
                return await fn(*a, **kw)
            if hit is not None:
                return hit
            out = await fn(*a, **kw)
            try:
                await set_json(key, out, ttl)
            except ERR:
                mark_down()
            return out
        return wrap
    return deco

async def invalidate(prefix: str) -> None:
    async for k in r.scan_iter(f"{prefix}:*"):
        await r.delete(k)

async def claim_idempotency(key: str) -> bool:
    return bool(await r.set(f"idem:{key}", "1", nx=True, ex=IDEMPOTENCY_TTL_S))
