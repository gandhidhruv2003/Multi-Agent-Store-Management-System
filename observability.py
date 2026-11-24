import functools
import inspect
import logging
import os
import time
from langsmith import traceable
from config import LANGSMITH_API_KEY, LANGSMITH_PROJECT, LANGSMITH_TRACING
from logger import get_logger

os.environ["LANGSMITH_TRACING"] = str(LANGSMITH_TRACING).lower()
os.environ["LANGSMITH_PROJECT"] = LANGSMITH_PROJECT
if LANGSMITH_API_KEY:
    os.environ["LANGSMITH_API_KEY"] = LANGSMITH_API_KEY

log = get_logger("agents")

def _ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)

def traced(name: str, run_type: str = "chain", ok_level: int = logging.INFO):
    def deco(fn):
        inner = traceable(name=name, run_type=run_type)(fn)
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def wrapper(*a, **kw):
                t0 = time.perf_counter()
                try:
                    out = await inner(*a, **kw)
                except Exception as e:
                    log.error("call %s failed after %dms: %s: %s", name, _ms(t0), type(e).__name__, e, exc_info=True)
                    raise
                log.log(ok_level, "call %s ok %dms", name, _ms(t0))
                return out
        else:
            @functools.wraps(fn)
            def wrapper(*a, **kw):
                t0 = time.perf_counter()
                try:
                    out = inner(*a, **kw)
                except Exception as e:
                    log.error("call %s failed after %dms: %s: %s", name, _ms(t0), type(e).__name__, e, exc_info=True)
                    raise
                log.log(ok_level, "call %s ok %dms", name, _ms(t0))
                return out
        return wrapper
    return deco
