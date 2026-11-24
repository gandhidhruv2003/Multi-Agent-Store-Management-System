import logging
import re
from datetime import datetime, timedelta, timezone
from redis.exceptions import RedisError
from sqlalchemy import delete, select, update
from cache import cached
from config import CATALOG_TTL_S, RESERVATION_TTL_MINUTES
from models import Product, Session, StockReservation
from observability import traced
from logger import audit, audited, get_logger
from schemas import AgentName, Envelope, ItemQuery, Line, LineStatus, OrderCheckRequest, OrderCheckResult, ReserveResult, Resolution, ShortfallReport, Variant

_STOP = {"of", "the", "and", "for", "with", "pack"}
_UNITS = {
        "kg": "kg",
        "g": "g", 
        "gm": "g", 
        "ml": "ml", 
        "l": "l", 
        "ltr": "l", 
        "litre": "l", 
        "liter": "l", 
        "pcs": "pcs", 
        "pc": "pcs"
    }
_SIZE_RE = re.compile(r"(\d+)\s*(kg|gm|g|ml|ltr|litre|liter|l|pcs|pc)\b")

def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

def _norm(text: str) -> str:
    t = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return _SIZE_RE.sub(lambda m: m.group(1) + _UNITS[m.group(2)], t).strip()

def _words(norm: str) -> set[str]:
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in norm.split()}

def _merge(items: list[Line]) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        out[it.sku] = out.get(it.sku, 0) + it.qty
    return out

async def _catalog_db() -> list[dict]:
    async with Session() as s:
        rows = (await s.execute(select(Product.sku, Product.name, Product.brand, Product.size))).all()
    return [{"sku": r.sku, "name": r.name, "brand": r.brand, "size": r.size} for r in rows]

@cached("catalog", CATALOG_TTL_S)
async def _catalog_cached() -> list[dict]:
    return await _catalog_db()

async def _catalog() -> list[dict]:
    try:
        return await _catalog_cached()
    except (RedisError, OSError):
        return await _catalog_db()

async def _live(s, skus) -> dict[str, Product]:
    rows = (await s.execute(select(Product).where(Product.sku.in_(list(skus))))).scalars().all()
    return {p.sku: p for p in rows}

def _match(text: str, catalog: list[dict]) -> tuple[bool, list[dict]]:
    nq = _norm(text)
    qwords = _words(nq)
    padded = f" {nq} "
    cands = [p for p in catalog if _words(_norm(p["name"])) <= qwords]
    exact = bool(cands)
    if not cands:
        cands = [p for p in catalog if (_words(_norm(p["name"])) - _STOP) & qwords]
    for key in ("brand", "size"):
        hits = [p for p in cands if f" {_norm(p[key])} " in padded]
        if hits:
            cands = hits
    return exact, cands

@traced("order_agent.resolve_items")
async def resolve_items(queries: list[ItemQuery]) -> list[Resolution]:
    catalog = await _catalog()
    matched = [_match(q.text, catalog) for q in queries]
    skus = {c["sku"] for _, cands in matched for c in cands}
    async with Session() as s:
        live = await _live(s, skus) if skus else {}
    out = []
    for q, (exact, cands) in zip(queries, matched):
        opts = sorted([Variant(sku=c["sku"], name=c["name"], brand=c["brand"], size=c["size"],
                        price=live[c["sku"]].price, stock=live[c["sku"]].stock)
                for c in cands if c["sku"] in live], key=lambda v: v.sku)    # stable numbering for customer
        if not opts:
            out.append(Resolution(query=q.text, qty=q.qty, status="not_found"))
        elif exact and len(opts) == 1:
            out.append(Resolution(query=q.text, qty=q.qty, status="resolved", sku=opts[0].sku, options=opts))
        else:
            out.append(Resolution(query=q.text, qty=q.qty, status="ambiguous", options=opts))
    return out

@traced("order_agent.check_availability")
async def check_availability(items: list[Line], customer_id: str) -> OrderCheckResult:
    want = _merge(items)
    async with Session() as s:
        live = await _live(s, want)
        unknown = [k for k in want if k not in live]
        if unknown:
            raise ValueError(f"unknown sku: {unknown}")
        names = {p.name for p in live.values()}
        in_stock = (await s.execute(select(Product).where(Product.name.in_(names), Product.stock > 0))).scalars().all()
    lines, shortfalls = [], []
    for sku, qty in want.items():
        p = live[sku]
        status = "full" if p.stock >= qty else ("partial" if p.stock > 0 else "none")
        alts = [a.sku for a in sorted(in_stock, key=lambda a: -a.stock) if a.name == p.name and a.sku != sku]
        lines.append(LineStatus(sku=sku, requested=qty, available=p.stock, price=p.price, status=status, alternatives=[] if status == "full" else alts))
        if status != "full":
            shortfalls.append(ShortfallReport(sku=sku, requested=qty, available=p.stock, customer_id=customer_id))
    return OrderCheckResult(lines=lines, all_available=not shortfalls, shortfalls=shortfalls)

@traced("order_agent.handle")
async def handle(env: Envelope[OrderCheckRequest]) -> Envelope[OrderCheckResult]:
    result = await check_availability(env.payload.items, env.customer_id)
    return Envelope[OrderCheckResult](trace_id=env.trace_id, session_id=env.session_id, customer_id=env.customer_id, sender=AgentName.ORDER, receiver=AgentName.SUPERVISOR, payload=result)

class _Short(Exception):
    def __init__(self, sku: str):
        self.sku = sku

async def _release_in_tx(s, session_id: str) -> int:
    rows = (await s.execute(select(StockReservation).where(StockReservation.session_id == session_id).order_by(StockReservation.sku))).scalars().all()
    n = 0
    for r in rows:
        gone = await s.execute(delete(StockReservation).where(StockReservation.id == r.id))
        if gone.rowcount == 1:
            await s.execute(update(Product).where(Product.sku == r.sku).values(stock=Product.stock + r.qty))
            n += r.qty
    return n

@audited("stock.reserve", lambda a, r: dict(session=a["session_id"], ok=r.ok, items=",".join(f"{l.sku}x{l.qty}" for l in r.reserved) or "-", failed_sku=r.failed_sku or "-"), warn_if=lambda r: not r.ok)
@traced("order_agent.reserve")
async def reserve(session_id: str, items: list[Line]) -> ReserveResult:
    want = _merge(items)
    expires = _now() + timedelta(minutes=RESERVATION_TTL_MINUTES)
    try:
        async with Session() as s, s.begin():
            await _release_in_tx(s, session_id)
            for sku in sorted(want):
                r = await s.execute(update(Product).where(Product.sku == sku, Product.stock >= want[sku]).values(stock=Product.stock - want[sku]))
                if r.rowcount != 1:
                    raise _Short(sku)
                s.add(StockReservation(session_id=session_id, sku=sku, qty=want[sku], expires_at=expires))
    except _Short as e:
        return ReserveResult(ok=False, failed_sku=e.sku)
    return ReserveResult(ok=True, reserved=[Line(sku=k, qty=v) for k, v in want.items()], expires_at=expires)

release_in_tx = _release_in_tx

async def confirm_in_tx(s, session_id: str | None) -> bool:
    rows = (await s.execute(select(StockReservation).where(StockReservation.session_id == session_id))).scalars().all()
    if not rows:
        return False
    if any(r.expires_at < _now() for r in rows):
        await _release_in_tx(s, session_id)
        return False
    for r in rows:
        gone = await s.execute(delete(StockReservation).where(StockReservation.id == r.id))
        if gone.rowcount != 1:
            return False
    return True

@audited("stock.confirm", lambda a, r: dict(session=a["session_id"], ok=r), warn_if=lambda r: not r)
@traced("order_agent.confirm")
async def confirm(session_id: str) -> bool:
    async with Session() as s, s.begin():
        return await confirm_in_tx(s, session_id)

@audited("stock.release", lambda a, r: dict(session=a["session_id"], units=r), skip_if=lambda r: r == 0)
@traced("order_agent.release_session")
async def release_session(session_id: str) -> int:
    async with Session() as s, s.begin():
        return await _release_in_tx(s, session_id)

@audited("stock.sweep", lambda a, r: dict(units=r), skip_if=lambda r: r == 0)
@traced("order_agent.sweep_expired", ok_level=logging.DEBUG)
async def sweep_expired() -> int:
    async with Session() as s, s.begin():
        sids = (await s.execute(select(StockReservation.session_id).where(StockReservation.expires_at < _now()).distinct())).scalars().all()
        return sum([await _release_in_tx(s, sid) for sid in sids])
