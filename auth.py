import time
import jwt
import cache
from config import JWT_SECRET, JWT_TTL_S, RATE_LIMIT_PER_MIN

class AuthError(Exception):
    pass

def make_token(customer_id: str, ttl_s: int | None = None) -> str:
    now = int(time.time())
    return jwt.encode({"sub": customer_id, "iat": now, "exp": now + (JWT_TTL_S if ttl_s is None else ttl_s)}, JWT_SECRET, algorithm="HS256")

def customer_from_token(token: str) -> str:
    try:
        claims = jwt.decode(token, JWT_SECRET, algorithms=["HS256"], options={"require": ["exp", "sub"]})   # "none" alg refused
    except jwt.PyJWTError as e:
        raise AuthError(type(e).__name__) from e
    sub = claims.get("sub")
    if not isinstance(sub, str) or not sub.strip() or len(sub) > 64:
        raise AuthError("bad subject")
    return sub.strip()

_mem_hits: dict[tuple[str, int], int] = {}

async def allow(customer_id: str) -> bool:
    minute = int(time.time() // 60)
    if cache.redis_ok():
        try:
            key = f"rl:{customer_id}:{minute}"
            n = await cache.r.incr(key)
            if n == 1:
                await cache.r.expire(key, 70)
            return n <= RATE_LIMIT_PER_MIN
        except cache.ERR:
            cache.mark_down()
    for k in [k for k in _mem_hits if k[1] < minute]:
        del _mem_hits[k]
    _mem_hits[(customer_id, minute)] = _mem_hits.get((customer_id, minute), 0) + 1
    return _mem_hits[(customer_id, minute)] <= RATE_LIMIT_PER_MIN
