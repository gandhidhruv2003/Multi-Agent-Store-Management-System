import json
import uuid
from contextlib import asynccontextmanager
import cache
from config import SESSION_LOCK_TTL_S, SESSION_TTL_S
from logger import get_logger
from schemas import SessionState

log = get_logger("session_store")
_mem: dict[str, str] = {}
_mem_out: dict[str, list[str]] = {}
_mem_locks: set[str] = set()

async def _try(op): 
    if not cache.redis_ok():
        return False, None
    try:
        return True, await op()
    except cache.ERR:
        cache.mark_down()
        return False, None

async def peek(sid: str) -> SessionState | None:
    ok, raw = await _try(lambda: cache.r.get(f"session:{sid}"))
    if not ok:
        raw = _mem.get(sid)
    return SessionState.model_validate_json(raw) if raw else None

async def load(sid: str, customer_id: str) -> SessionState:
    return await peek(sid) or SessionState(customer_id=customer_id)

async def save(sid: str, st: SessionState) -> None:
    raw = st.model_dump_json()
    ok, _ = await _try(lambda: cache.r.set(f"session:{sid}", raw, ex=SESSION_TTL_S))
    if not ok:
        _mem[sid] = raw

async def push_outbox(sid: str, text: str) -> None:
    ok, _ = await _try(lambda: cache.r.rpush(f"outbox:{sid}", text))
    if ok:
        await _try(lambda: cache.r.expire(f"outbox:{sid}", SESSION_TTL_S))
    else:
        _mem_out.setdefault(sid, []).append(text)

async def pop_outbox(sid: str) -> list[str]:
    ok, first = await _try(lambda: cache.r.lpop(f"outbox:{sid}"))
    if not ok:
        return _mem_out.pop(sid, [])
    out = []
    while first is not None:
        out.append(first)
        ok, first = await _try(lambda: cache.r.lpop(f"outbox:{sid}"))
        if not ok:
            break
    return out

@asynccontextmanager
async def locked(sid: str):
    token, key = uuid.uuid4().hex, f"lock:{sid}"
    ok, got = await _try(lambda: cache.r.set(key, token, nx=True, ex=SESSION_LOCK_TTL_S))
    via_mem = not ok
    if via_mem:
        got = sid not in _mem_locks
        if got:
            _mem_locks.add(sid)
    try:
        yield bool(got)
    finally:
        if got:
            if via_mem:
                _mem_locks.discard(sid)
            else:
                ok, cur = await _try(lambda: cache.r.get(key))
                if ok and cur == token:
                    await _try(lambda: cache.r.delete(key))

def reset_memory() -> None:
    _mem.clear(); _mem_out.clear(); _mem_locks.clear()
