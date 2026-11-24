from datetime import datetime, timezone
from uuid import UUID, uuid4
from sqlalchemy import JSON, CheckConstraint, ForeignKey, Index, String, func, text
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from logger import get_logger
from config import DATABASE_URL, DB_ECHO, DB_MAX_OVERFLOW, DB_POOL_SIZE, DEFAULT_REORDER_QTY

def normalize_url(url: str) -> str:
    for old in ("postgres://", "postgresql://"):
        if url.startswith(old):
            return "postgresql+asyncpg://" + url[len(old):]
    return url

def mask_url(url: str) -> str:
    return make_url(url).render_as_string(hide_password=True)

DB_URL = normalize_url(DATABASE_URL)
IS_SQLITE = DB_URL.startswith("sqlite")

if not IS_SQLITE and not DB_URL.startswith("postgresql+asyncpg://"):
    raise RuntimeError("DATABASE_URL must look like postgresql+asyncpg://user:password@host:5432/dbname")

_kw = {} if IS_SQLITE else {"pool_size": DB_POOL_SIZE, "max_overflow": DB_MAX_OVERFLOW, "pool_pre_ping": True, "connect_args": {"server_settings": {"timezone": "UTC"}}}
engine = create_async_engine(DB_URL, echo=DB_ECHO, **_kw)
log = get_logger(__name__)
Session = async_sessionmaker(engine, expire_on_commit=False)

class Base(DeclarativeBase):
    pass

class Product(Base):
    __tablename__ = "products"
    sku: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] 
    brand: Mapped[str]
    size: Mapped[str]
    price: Mapped[float]
    stock: Mapped[int] = mapped_column(default=0)
    reorder_qty: Mapped[int] = mapped_column(default=DEFAULT_REORDER_QTY)
    __table_args__ = (
        CheckConstraint("stock >= 0", name="stock_non_negative"),
        Index("ix_products_name", "name"),
    )

class Vendor(Base):
    __tablename__ = "vendors"
    vendor_id: Mapped[str] = mapped_column(primary_key=True)
    name: Mapped[str]

class VendorProduct(Base):
    __tablename__ = "vendor_products"
    vendor_id: Mapped[str] = mapped_column(ForeignKey("vendors.vendor_id"), primary_key=True)
    sku: Mapped[str] = mapped_column(ForeignKey("products.sku"), primary_key=True)
    unit_cost: Mapped[float]
    stock: Mapped[int]

class Order(Base):
    __tablename__ = "orders"
    order_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    customer_id: Mapped[str] = mapped_column(index=True)
    total: Mapped[float]
    method: Mapped[str]
    status: Mapped[str] = mapped_column(default="pending")
    payment_ref: Mapped[str | None]
    delivered_at: Mapped[datetime | None]
    session_id: Mapped[str | None] = mapped_column(index=True) 
    idempotency_key: Mapped[str | None] = mapped_column(unique=True)
    delivered_at: Mapped[datetime | None]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    items: Mapped[list["OrderItem"]] = relationship(back_populates="order")

class OrderItem(Base):
    __tablename__ = "order_items"
    id: Mapped[int] = mapped_column(primary_key=True)
    order_id: Mapped[UUID] = mapped_column(ForeignKey("orders.order_id"), index=True)
    sku: Mapped[str] = mapped_column(ForeignKey("products.sku"))
    qty: Mapped[int]
    unit_price: Mapped[float]
    order: Mapped[Order] = relationship(back_populates="items")

class StockReservation(Base):
    __tablename__ = "stock_reservations"
    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(index=True)
    sku: Mapped[str] = mapped_column(ForeignKey("products.sku"))
    qty: Mapped[int]
    expires_at: Mapped[datetime] = mapped_column(index=True)

class UnmetDemand(Base):
    __tablename__ = "unmet_demand_log"
    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[str]
    sku: Mapped[str]
    requested: Mapped[int]
    available: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

class ReorderProposalRow(Base):
    __tablename__ = "reorder_proposals"
    id: Mapped[int] = mapped_column(primary_key=True)
    sku: Mapped[str]
    vendor_id: Mapped[str]
    qty: Mapped[int]
    unit_cost: Mapped[float]
    status: Mapped[str] = mapped_column(default="pending")  # pending|approved|changed|rejected|received
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    decided_at: Mapped[datetime | None]
    __table_args__ = (Index("uq_one_pending_per_sku", "sku", unique=True, sqlite_where=text("status = 'pending'"), postgresql_where=text("status = 'pending'")),    )

class Refund(Base):
    __tablename__ = "refunds"
    id: Mapped[int] = mapped_column(primary_key=True)
    order_id: Mapped[UUID] = mapped_column(ForeignKey("orders.order_id"), index=True)
    amount: Mapped[float]
    method: Mapped[str]
    reason: Mapped[str]
    approved_by: Mapped[str] = mapped_column(default="system")   # post_delivery | human | system
    status: Mapped[str] = mapped_column(default="pending")       # pending | done | failed
    gateway_ref: Mapped[str | None]
    idempotency_key: Mapped[str | None] = mapped_column(unique=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class RefundItem(Base):
    __tablename__ = "refund_items"
    id: Mapped[int] = mapped_column(primary_key=True)
    refund_id: Mapped[int] = mapped_column(ForeignKey("refunds.id"), index=True)
    sku: Mapped[str]
    qty: Mapped[int]

class Claim(Base):
    __tablename__ = "claims"
    id: Mapped[int] = mapped_column(primary_key=True)
    order_id: Mapped[UUID] = mapped_column(ForeignKey("orders.order_id"), index=True)
    customer_id: Mapped[str] = mapped_column(index=True)
    idempotency_key: Mapped[str] = mapped_column(unique=True)
    complaint: Mapped[str]
    auto_judged: Mapped[bool] = mapped_column(default=False)    # only ONE claim per order gets the AI judge
    status: Mapped[str] = mapped_column(default="decided")      # judging | decided
    issue: Mapped[str | None]
    verdict: Mapped[str | None]                                 # genuine | fraud | unsure
    route: Mapped[str | None]                                   # refund | human
    confidence: Mapped[float | None]
    reason: Mapped[str | None]
    refund_amount: Mapped[float] = mapped_column(default=0.0)
    items_json: Mapped[list | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    __table_args__ = (Index("uq_one_auto_claim_per_order", "order_id", unique=True, sqlite_where=text("auto_judged = 1"), postgresql_where=text("auto_judged = true")), )

async def init_db() -> None:
    async with engine.begin() as conn:
        if not IS_SQLITE:
            await conn.execute(text("select pg_advisory_xact_lock(727201)"))
        await conn.run_sync(Base.metadata.create_all)
    log.info("database ready %s", mask_url(DB_URL))
