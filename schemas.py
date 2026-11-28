from datetime import datetime
from enum import Enum
from typing import Generic, Literal, TypeVar
from uuid import UUID, uuid4
from pydantic import BaseModel, Field, model_validator
from config import MAX_ITEM_QTY

T = TypeVar("T")

class AgentName(str, Enum):
    SUPERVISOR = "supervisor"
    ORDER = "order_placement"
    INVENTORY = "inventory_management"
    PAYMENT = "payment"
    POST_DELIVERY = "post_delivery"
    OCR = "ocr"

class Intent(str, Enum):
    ADD = "add_items"
    BROWSE = "browse"
    REMOVE = "remove_items"
    CART = "show_cart"
    CHOOSE = "choose"
    YES = "yes"
    NO = "no"
    CHECKOUT = "checkout"
    METHOD = "set_method"
    CANCEL = "cancel"
    CLAIM = "claim"
    HUMAN = "human"
    SMALLTALK = "smalltalk"

class Envelope(BaseModel, Generic[T]):
    trace_id: UUID = Field(default_factory=uuid4)
    session_id: str
    customer_id: str
    sender: AgentName
    receiver: AgentName
    payload: T

class Line(BaseModel):
    sku: str
    qty: int = Field(gt=0, le=MAX_ITEM_QTY)

class ItemQuery(BaseModel):
    text: str = Field(min_length=1)
    qty: int = Field(gt=0, le=MAX_ITEM_QTY)

class Variant(BaseModel):
    sku: str
    name: str
    brand: str
    size: str
    price: float
    stock: int

class Resolution(BaseModel):
    query: str
    qty: int
    status: Literal["resolved", "ambiguous", "not_found"]
    sku: str | None = None
    options: list[Variant] = []

class OrderCheckRequest(BaseModel):
    items: list[Line]

class LineStatus(BaseModel):
    sku: str
    requested: int
    available: int
    price: float
    status: Literal["full", "partial", "none"]
    alternatives: list[str] = []

class ShortfallReport(BaseModel):
    sku: str
    requested: int
    available: int
    customer_id: str

class OrderCheckResult(BaseModel):
    lines: list[LineStatus]
    all_available: bool
    shortfalls: list[ShortfallReport] = []

class ReserveResult(BaseModel):
    ok: bool
    reserved: list[Line] = []
    failed_sku: str | None = None
    expires_at: datetime | None = None

class ReorderProposal(BaseModel):
    id: int | None = None
    sku: str
    vendor_id: str
    qty: int = Field(gt=0)
    unit_cost: float
    status: Literal["pending", "approved", "changed", "rejected", "received"] = "pending"

class InventoryRequest(BaseModel):
    shortfalls: list[ShortfallReport]
    
class ProposalOutcome(BaseModel):
    sku: str
    action: Literal["created", "already_pending", "order_in_transit", "recently_rejected", "no_vendor"]
    proposal_id: int | None = None
    vendor_id: str | None = None
    qty: int | None = None
    unit_cost: float | None = None
    reason: str = ""
    
class InventoryResult(BaseModel):
    outcomes: list[ProposalOutcome]
    logged: int

# owner approve / reject / receive
class DecisionResult(BaseModel): 
    ok: bool
    proposal_id: int
    status: str | None = None
    reason: str = ""

class UnmetDemandRow(BaseModel):
    sku: str
    times: int
    units_short: int
    last_asked: datetime | None = None

class BillRequest(BaseModel):
    customer_id: str
    session_id: str
    idempotency_key: str = Field(min_length=6)
    items: list[Line] = Field(min_length=1)
    prices: dict[str, float]
    method: Literal["upi", "card"]

class BillLine(BaseModel):
    sku: str
    qty: int
    unit_price: float
    line_total: float

class Bill(BaseModel):
    order_id: UUID | None = None
    total: float
    method: Literal["upi", "card"]
    status: Literal["paid", "failed", "pending"]
    payment_ref: str | None = None
    lines: list[BillLine] = []
    pay_before: datetime | None = None
    reason: str = ""

class PaymentResult(BaseModel):
    ok: bool
    order_id: UUID
    status: str | None = None
    reason: str = ""

class RefundRequest(BaseModel):
    order_id: UUID
    items: list[Line] = Field(min_length=1)
    reason: str
    approved_by: Literal["post_delivery", "human"]
    idempotency_key: str = Field(min_length=6)

class RefundResult(BaseModel):
    ok: bool
    order_id: UUID
    refund_id: int | None = None
    amount: float | None = None
    method: str | None = None
    status: str | None = None
    reason: str = ""

class ClaimRequest(BaseModel):
    order_id: UUID
    customer_id: str
    complaint: str = Field(min_length=5, max_length=2000)
    idempotency_key: str = Field(min_length=6)

class VerdictFlags(BaseModel):
    genuine: Literal[0, 1] = 0
    fraud: Literal[0, 1] = 0
    unsure: Literal[0, 1] = 0

    @model_validator(mode="after")
    def _exactly_one(self):
        if self.genuine + self.fraud + self.unsure != 1:
            raise ValueError("exactly one of genuine / fraud / unsure must be 1")
        return self

    @property
    def label(self) -> str:
        return "genuine" if self.genuine else ("fraud" if self.fraud else "unsure")

    @classmethod
    def of(cls, label: str) -> "VerdictFlags":
        return cls(**{label: 1})

class Judgement(BaseModel):
    verdict: VerdictFlags
    confidence: float = Field(ge=0, le=1)
    reason: str
    issue: Literal["spoiled", "missing", "wrong_item", "damaged", "other"] = "other"
    refund_items: list[Line] = []
    
class ClaimVerdict(BaseModel):
    order_id: UUID
    verdict: VerdictFlags
    confidence: float = Field(ge=0, le=1)
    reason: str
    route: Literal["refund", "human"]
    claim_id: int | None = None
    refund_items: list[Line] = []
    refund_amount: float = 0.0
    
class OrderSummary(BaseModel):
    order_id: UUID
    delivered_at: datetime | None
    total: float
    items: list[str]
    
class HumanClaim(BaseModel):
    claim_id: int
    order_id: UUID
    customer_id: str
    verdict: VerdictFlags | None
    reason: str | None
    complaint: str
    created_at: datetime | None = None

class Understanding(BaseModel):
    intent: Intent
    items: list[ItemQuery] = []
    choice: int | None = Field(default=None, ge=1, le=20)
    payment_method: Literal["upi", "card"] | None = None

class CartItem(BaseModel):
    sku: str
    name: str
    brand: str
    size: str
    qty: int
    price: float

class Pending(BaseModel):
    kind: Literal["pick_variant", "partial", "pick_order"]
    query: str = ""
    qty: int = 0
    options: list[Variant] = []
    item: Variant | None = None
    available: int = 0
    orders: list[OrderSummary] = []

class SessionState(BaseModel):
    customer_id: str
    sid: str = ""
    stage: Literal["browsing", "awaiting_payment", "human"] = "browsing"
    cart: list[CartItem] = []
    pendings: list[Pending] = []
    method: Literal["upi", "card"] | None = None
    want_checkout: bool = False
    attempt: int = 0
    order_id: UUID | None = None
    bill: Bill | None = None
    claim_text: str | None = None

class Reply(BaseModel):
    text: str
    stage: str
    cart: list[CartItem] = []
    cart_total: float = 0.0
    bill: Bill | None = None
    handoff: bool = False
    timings: dict[str, int] = {} 
