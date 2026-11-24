from datetime import datetime, timedelta, timezone
from sqlalchemy import desc, func, select, update
from sqlalchemy.exc import IntegrityError
from config import REJECT_COOLDOWN_HOURS
from logger import audited
from models import Product, ReorderProposalRow, Session, UnmetDemand, VendorProduct
from observability import traced
from schemas import AgentName, DecisionResult, Envelope, InventoryRequest, InventoryResult, ProposalOutcome, ReorderProposal, ShortfallReport, UnmetDemandRow

_OPEN = ("approved", "changed")

def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

class _Fail(Exception):
    pass

def _schema(r: ReorderProposalRow) -> ReorderProposal:
    return ReorderProposal(id=r.id, sku=r.sku, vendor_id=r.vendor_id, qty=r.qty, unit_cost=r.unit_cost, status=r.status)

def _outcome(action: str, sku: str, row=None, reason: str = "") -> ProposalOutcome:
    if row is None:
        return ProposalOutcome(sku=sku, action=action, reason=reason)
    return ProposalOutcome(sku=sku, action=action, proposal_id=row.id, vendor_id=row.vendor_id, qty=row.qty, unit_cost=row.unit_cost, reason=reason)

async def _propose(sku: str, deficit: int) -> ProposalOutcome:
    async with Session() as s:
        p = await s.get(Product, sku)
        if p is None:
            return _outcome("no_vendor", sku, reason="unknown sku")
        rows = (await s.execute(select(ReorderProposalRow).where(
            ReorderProposalRow.sku == sku, ReorderProposalRow.status.in_(("pending",) + _OPEN)))).scalars().all()
        for r in rows:
            if r.status == "pending":
                return _outcome("already_pending", sku, r)
        if rows:
            return _outcome("order_in_transit", sku, rows[0], "already ordered, waiting for delivery")
        cutoff = _now() - timedelta(hours=REJECT_COOLDOWN_HOURS)
        rej = (await s.execute(select(ReorderProposalRow).where(
            ReorderProposalRow.sku == sku, ReorderProposalRow.status == "rejected",
            ReorderProposalRow.decided_at >= cutoff).limit(1))).scalars().first()
        if rej:
            return _outcome("recently_rejected", sku, rej, f"owner rejected within {REJECT_COOLDOWN_HOURS}h")

        want = max(p.reorder_qty, deficit)

        def cheapest(min_stock: int):
            return (select(VendorProduct).where(VendorProduct.sku == sku, VendorProduct.stock >= min_stock).order_by(VendorProduct.unit_cost, VendorProduct.vendor_id).limit(1))

        vp = (await s.execute(cheapest(want))).scalars().first()
        qty = want
        if vp is None:
            vp = (await s.execute(cheapest(max(deficit, 1)))).scalars().first()
            qty = min(want, vp.stock) if vp else 0
        if vp is None:
            return _outcome("no_vendor", sku, reason="no vendor has enough stock")

        row = ReorderProposalRow(sku=sku, vendor_id=vp.vendor_id, qty=qty, unit_cost=vp.unit_cost, status="pending")
        s.add(row)
        try:
            await s.commit()
        except IntegrityError:
            await s.rollback()
            existing = (await s.execute(select(ReorderProposalRow).where(
                ReorderProposalRow.sku == sku, ReorderProposalRow.status == "pending"))).scalars().first()
            return _outcome("already_pending", sku, existing)
        return _outcome("created", sku, row)

@audited("restock.shortfalls", lambda a, r: dict(logged=r.logged, outcomes=",".join(f"{o.sku}:{o.action}" for o in r.outcomes) or "-"))
@traced("inventory_agent.handle_shortfalls")
async def handle_shortfalls(reports: list[ShortfallReport]) -> InventoryResult:
    async with Session() as s, s.begin():
        for r in reports:
            s.add(UnmetDemand(customer_id=r.customer_id, sku=r.sku, requested=r.requested, available=r.available))
    gap: dict[str, int] = {}
    for r in reports:
        gap[r.sku] = max(gap.get(r.sku, 0), r.requested - r.available)
    outcomes = [await _propose(sku, g) for sku, g in gap.items()]
    return InventoryResult(outcomes=outcomes, logged=len(reports))

@traced("inventory_agent.handle")
async def handle(env: Envelope[InventoryRequest]) -> Envelope[InventoryResult]:
    result = await handle_shortfalls(env.payload.shortfalls)
    return Envelope[InventoryResult](trace_id=env.trace_id, session_id=env.session_id, customer_id=env.customer_id, sender=AgentName.INVENTORY, receiver=AgentName.SUPERVISOR, payload=result)

@traced("inventory_agent.list_pending")
async def list_pending() -> list[ReorderProposal]:
    async with Session() as s:
        rows = (await s.execute(select(ReorderProposalRow).where(ReorderProposalRow.status == "pending").order_by(ReorderProposalRow.created_at, ReorderProposalRow.id))).scalars().all()
    return [_schema(r) for r in rows]

@audited("restock.approve", lambda a, r: dict(proposal=r.proposal_id, ok=r.ok, status=r.status or "-", reason=r.reason or "-"), warn_if=lambda r: not r.ok)
@traced("inventory_agent.approve")
async def approve(proposal_id: int, vendor_id: str | None = None, qty: int | None = None) -> DecisionResult:
    try:
        async with Session() as s, s.begin():
            row = await s.get(ReorderProposalRow, proposal_id)
            if row is None:
                raise _Fail("proposal not found")
            v = vendor_id or row.vendor_id
            q = row.qty if qty is None else qty
            if q <= 0:
                raise _Fail("qty must be more than 0")
            vp = await s.get(VendorProduct, (v, row.sku))
            if vp is None:
                raise _Fail(f"vendor {v} does not sell {row.sku}")
            status = "changed" if (v != row.vendor_id or q != row.qty) else "approved"
            claim = await s.execute(update(ReorderProposalRow).where(ReorderProposalRow.id == proposal_id, ReorderProposalRow.status == "pending").values(status=status, vendor_id=v, qty=q, unit_cost=vp.unit_cost, decided_at=_now()))
            if claim.rowcount != 1:
                raise _Fail(f"already {row.status}")
            take = await s.execute(update(VendorProduct).where(VendorProduct.vendor_id == v, VendorProduct.sku == row.sku, VendorProduct.stock >= q).values(stock=VendorProduct.stock - q))
            if take.rowcount != 1:
                raise _Fail(f"vendor {v} does not have {q} in stock")
    except _Fail as e:
        return DecisionResult(ok=False, proposal_id=proposal_id, reason=str(e))
    return DecisionResult(ok=True, proposal_id=proposal_id, status=status)

@audited("restock.reject", lambda a, r: dict(proposal=r.proposal_id, ok=r.ok, status=r.status or "-", reason=r.reason or "-"), warn_if=lambda r: not r.ok)
@traced("inventory_agent.reject")
async def reject(proposal_id: int) -> DecisionResult:
    async with Session() as s, s.begin():
        r = await s.execute(update(ReorderProposalRow).where(ReorderProposalRow.id == proposal_id, ReorderProposalRow.status == "pending").values(status="rejected", decided_at=_now()))
    if r.rowcount != 1:
        return DecisionResult(ok=False, proposal_id=proposal_id, reason="not found or not pending")
    return DecisionResult(ok=True, proposal_id=proposal_id, status="rejected")

@audited("restock.receive", lambda a, r: dict(proposal=r.proposal_id, ok=r.ok, status=r.status or "-", reason=r.reason or "-"), warn_if=lambda r: not r.ok)
@traced("inventory_agent.receive")
async def receive(proposal_id: int) -> DecisionResult:
    try:
        async with Session() as s, s.begin():
            row = await s.get(ReorderProposalRow, proposal_id)
            if row is None:
                raise _Fail("proposal not found")
            claim = await s.execute(update(ReorderProposalRow).where(ReorderProposalRow.id == proposal_id, ReorderProposalRow.status.in_(_OPEN)).values(status="received"))
            if claim.rowcount != 1:
                raise _Fail(f"cannot receive a {row.status} proposal")
            await s.execute(update(Product).where(Product.sku == row.sku).values(stock=Product.stock + row.qty))
    except _Fail as e:
        return DecisionResult(ok=False, proposal_id=proposal_id, reason=str(e))
    return DecisionResult(ok=True, proposal_id=proposal_id, status="received")

@traced("inventory_agent.unmet_demand_report")
async def unmet_demand_report() -> list[UnmetDemandRow]:
    async with Session() as s:
        rows = (await s.execute(
            select(UnmetDemand.sku, func.count(), func.sum(UnmetDemand.requested - UnmetDemand.available), func.max(UnmetDemand.created_at)).group_by(UnmetDemand.sku).order_by(desc(func.count()), UnmetDemand.sku))).all()
    return [UnmetDemandRow(sku=r[0], times=r[1], units_short=int(r[2] or 0), last_asked=r[3]) for r in rows]
