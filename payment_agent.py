import logging
import uuid
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from uuid import UUID
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
import payment_gateway as gw
from models import Order, OrderItem, Product, Refund, RefundItem, Session, StockReservation
from observability import traced
from logger import audit, audited, get_logger
from order_agent import confirm_in_tx, release_in_tx
from schemas import AgentName, Bill, BillLine, BillRequest, Envelope, Line, PaymentResult, RefundRequest, RefundResult

_REFUNDABLE = ("paid", "partial_refund", "refund_due")
_PAID_LIKE = ("paid", "partial_refund", "refunded", "refund_due")

class _Fail(Exception):
    pass

def _d(x) -> Decimal:
    return Decimal(str(x)).quantize(Decimal("0.01"), ROUND_HALF_UP)

def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

def _merge(items: list[Line]) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        out[it.sku] = out.get(it.sku, 0) + it.qty
    return out

async def _lock(s, order_id) -> None:
    await s.execute(update(Order).where(Order.order_id == order_id).values(status=Order.status))

def _bill_status(order_status: str) -> str:
    return "paid" if order_status in _PAID_LIKE else ("failed" if order_status == "failed" else "pending")

async def _bill_from(s, o: Order) -> Bill:
    items = (await s.execute(select(OrderItem).where(OrderItem.order_id == o.order_id))).scalars().all()
    lines = [BillLine(sku=i.sku, qty=i.qty, unit_price=i.unit_price, line_total=float(_d(i.qty * _d(i.unit_price)))) for i in items]
    until = None
    if o.session_id and o.status == "pending":
        until = (await s.execute(select(func.min(StockReservation.expires_at)).where(StockReservation.session_id == o.session_id))).scalar()
    return Bill(order_id=o.order_id, total=o.total, method=o.method, status=_bill_status(o.status), payment_ref=o.payment_ref, lines=lines, pay_before=until)

def _no_bill(req: BillRequest, reason: str, lines: list[BillLine] | None = None) -> Bill:
    return Bill(order_id=None, total=0.0, method=req.method, status="failed", reason=reason, lines=lines or [])

@audited("bill.create", lambda a, r: dict(order=r.order_id or "-", customer=a["req"].customer_id, total=r.total, method=r.method, status=r.status, reason=r.reason or "-"), warn_if=lambda r: r.status == "failed")
@traced("payment_agent.create_bill")
async def create_bill(req: BillRequest) -> Bill:
    want = _merge(req.items)
    async with Session() as s:
        dup = (await s.execute(select(Order).where(Order.idempotency_key == req.idempotency_key))).scalars().first()
        if dup:
            return await _bill_from(s, dup)
        live = {p.sku: p for p in (await s.execute(select(Product).where(Product.sku.in_(list(want))))).scalars().all()}
        unknown = sorted(set(want) - set(live))
        if unknown:
            return _no_bill(req, f"unknown sku: {unknown}")
        lines = [BillLine(sku=k, qty=q, unit_price=live[k].price, line_total=float(_d(q * _d(live[k].price)))) for k, q in want.items()]
        stale = [k for k in want if k not in req.prices or _d(req.prices[k]) != _d(live[k].price)]
        if stale:
            return _no_bill(req, "price_changed", lines)
        holds = (await s.execute(select(StockReservation).where(StockReservation.session_id == req.session_id))).scalars().all()
        held: dict[str, int] = {}
        for h in holds:
            held[h.sku] = held.get(h.sku, 0) + h.qty
        if held != want or any(h.expires_at <= _now() for h in holds):
            return _no_bill(req, "no valid stock hold for this cart", lines)
        total = sum((_d(l.line_total) for l in lines), Decimal("0.00"))
        order = Order(customer_id=req.customer_id, total=float(total), method=req.method, status="pending", session_id=req.session_id, idempotency_key=req.idempotency_key)
        s.add(order)
        await s.flush()
        for l in lines:
            s.add(OrderItem(order_id=order.order_id, sku=l.sku, qty=l.qty, unit_price=l.unit_price))
        order.payment_ref = await gw.gateway.create_payment(order.order_id, float(total), req.method)
        try:
            await s.commit()
        except IntegrityError:
            await s.rollback()
            dup = (await s.execute(select(Order).where(Order.idempotency_key == req.idempotency_key))).scalars().first()
            return await _bill_from(s, dup)
        return await _bill_from(s, order)

@traced("payment_agent.handle")
async def handle(env: Envelope[BillRequest]) -> Envelope[Bill]:
    bill = await create_bill(env.payload)
    return Envelope[Bill](trace_id=env.trace_id, session_id=env.session_id, customer_id=env.customer_id, sender=AgentName.PAYMENT, receiver=AgentName.SUPERVISOR, payload=bill)

@audited("payment.confirm", lambda a, r: dict(order=r.order_id, amount=a["amount_paid"], ok=r.ok, status=r.status or "-", reason=r.reason or "-"), warn_if=lambda r: not r.ok)
@traced("payment_agent.confirm_payment")
async def confirm_payment(order_id: UUID, payment_ref: str, amount_paid: float) -> PaymentResult:
    refund_why = None
    try:
        async with Session() as s, s.begin():
            await _lock(s, order_id)
            o = await s.get(Order, order_id)
            if o is None:
                raise _Fail("order not found")
            if payment_ref != o.payment_ref:
                raise _Fail("payment_ref does not match")
            if _d(amount_paid) != _d(o.total):
                raise _Fail("amount does not match bill")
            if o.status in _PAID_LIKE and o.status != "refund_due":
                return PaymentResult(ok=True, order_id=order_id, status=o.status, reason="already paid")
            if o.status in ("failed", "refund_due"):               # money for a dead order: give it back
                o.status = "refund_due"
                refund_why = "order was cancelled or failed"
            elif o.status == "pending":
                o.status = "paid"
                if not await confirm_in_tx(s, o.session_id):
                    o.status = "refund_due"
                    refund_why = "stock hold expired"
            else:
                raise _Fail(f"cannot pay a {o.status} order")
    except _Fail as e:
        return PaymentResult(ok=False, order_id=order_id, reason=str(e))
    if refund_why is None:
        return PaymentResult(ok=True, order_id=order_id, status="paid")
    r = await _refund(order_id, None, refund_why, "system", f"auto:{order_id}:{uuid.uuid4().hex[:6]}")
    note = "money refunded" if r.ok else "refund pending, will retry"
    return PaymentResult(ok=False, order_id=order_id, status="refunded" if r.ok else "refund_due", reason=f"{refund_why}; {note}")

@audited("payment.fail", lambda a, r: dict(order=r.order_id, ok=r.ok, reason=r.reason or "-"), warn_if=lambda r: not r.ok)
@traced("payment_agent.fail_payment")
async def fail_payment(order_id: UUID) -> PaymentResult:
    try:
        async with Session() as s, s.begin():
            await _lock(s, order_id)
            o = await s.get(Order, order_id)
            if o is None:
                raise _Fail("order not found")
            if o.status == "failed":
                return PaymentResult(ok=True, order_id=order_id, status="failed", reason="already failed")
            if o.status != "pending":
                raise _Fail(f"cannot fail a {o.status} order")
            o.status = "failed"
            await release_in_tx(s, o.session_id)
    except _Fail as e:
        return PaymentResult(ok=False, order_id=order_id, reason=str(e))
    return PaymentResult(ok=True, order_id=order_id, status="failed")

async def _left(s, order_id):
    items = (await s.execute(select(OrderItem).where(OrderItem.order_id == order_id))).scalars().all()
    bought: dict[str, int] = {}
    price: dict[str, float] = {}
    for i in items:
        bought[i.sku] = bought.get(i.sku, 0) + i.qty
        price[i.sku] = i.unit_price
    rows = (await s.execute(select(RefundItem.sku, func.sum(RefundItem.qty)).join(Refund, Refund.id == RefundItem.refund_id).where(Refund.order_id == order_id, Refund.status.in_(("pending", "done"))).group_by(RefundItem.sku))).all()
    gone = {sku: int(q) for sku, q in rows}
    return bought, price, {k: bought[k] - gone.get(k, 0) for k in bought}

left_in_tx = _left
refundable_left = _left

def _result(order_id, r: Refund, reason: str = "") -> RefundResult:
    ok = r.status in ("pending", "done")
    return RefundResult(ok=ok, order_id=order_id, refund_id=r.id, amount=r.amount, method=r.method, status=r.status, reason=reason or ("" if ok else "earlier attempt failed, send a new idempotency_key"))

async def _refund(order_id: UUID, items: list[Line] | None, reason: str, approved_by: str, key: str) -> RefundResult:
    try:
        async with Session() as s, s.begin():
            await _lock(s, order_id)
            dup = (await s.execute(select(Refund).where(Refund.idempotency_key == key))).scalars().first()
            if dup:
                return _result(order_id, dup)
            o = await s.get(Order, order_id)
            if o is None:
                raise _Fail("order not found")
            if o.status not in _REFUNDABLE:
                raise _Fail(f"cannot refund a {o.status} order")
            bought, price, left = await _left(s, order_id)
            want = {k: v for k, v in left.items() if v > 0} if items is None else _merge(items)
            if not want:
                raise _Fail("nothing left to refund")
            for sku, q in want.items():
                if sku not in bought:
                    raise _Fail(f"{sku} is not in this order")
                if q > left[sku]:
                    raise _Fail(f"cannot refund {q} x {sku}, only {left[sku]} left")
            amount = sum((q * _d(price[sku]) for sku, q in want.items()), Decimal("0.00"))
            ref = Refund(order_id=order_id, amount=float(amount), method=o.method, reason=reason, approved_by=approved_by, status="pending", idempotency_key=key)
            s.add(ref)
            await s.flush()
            for sku, q in want.items():
                s.add(RefundItem(refund_id=ref.id, sku=sku, qty=q))
            rid, pay_ref, method, amt = ref.id, o.payment_ref, o.method, float(amount)
    except _Fail as e:
        audit("refund.rejected", logging.WARNING, order=order_id, by=approved_by, reason=str(e))
        return RefundResult(ok=False, order_id=order_id, reason=str(e))
    except IntegrityError:
        async with Session() as s:
            dup = (await s.execute(select(Refund).where(Refund.idempotency_key == key))).scalars().first()
        return _result(order_id, dup)

    try:
        gref = await gw.gateway.refund(pay_ref, amt, method)
    except gw.GatewayError as e:
        async with Session() as s, s.begin():
            await s.execute(update(Refund).where(Refund.id == rid).values(status="failed"))
        audit("refund.gateway_failed", logging.ERROR, order=order_id, refund=rid, amount=amt, method=method, error=type(e).__name__)
        return RefundResult(ok=False, order_id=order_id, refund_id=rid, amount=amt, method=method, status="failed", reason=f"gateway failed: {e}")
    async with Session() as s, s.begin():
        await _lock(s, order_id)
        await s.execute(update(Refund).where(Refund.id == rid).values(status="done", gateway_ref=gref))
        _, _, left = await _left(s, order_id)
        new = "refunded" if all(v == 0 for v in left.values()) else "partial_refund"
        await s.execute(update(Order).where(Order.order_id == order_id, Order.status.in_(_REFUNDABLE)).values(status=new))
    audit("refund.done", order=order_id, refund=rid, amount=amt, method=method, by=approved_by)
    return RefundResult(ok=True, order_id=order_id, refund_id=rid, amount=amt, method=method, status="done")

@traced("payment_agent.refund")
async def refund(req: RefundRequest) -> RefundResult:
    return await _refund(req.order_id, req.items, req.reason, req.approved_by, req.idempotency_key)

@audited("refund.sweep", lambda a, r: dict(refunded=r), skip_if=lambda r: r == 0)
@traced("payment_agent.sweep_refund_due", ok_level=logging.DEBUG)
async def sweep_refund_due() -> int:
    async with Session() as s:
        ids = (await s.execute(select(Order.order_id).where(Order.status == "refund_due"))).scalars().all()
    done = 0
    for oid in ids:
        r = await _refund(oid, None, "auto refund retry", "system", f"auto:{oid}:{uuid.uuid4().hex[:6]}")
        done += int(r.ok)
    return done
