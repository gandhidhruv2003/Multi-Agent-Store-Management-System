import asyncio
import hashlib
import hmac
import logging
import re
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import UUID
from fastapi import Depends, FastAPI, Header, HTTPException, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
import auth
import inventory_agent
import order_agent
import payment_agent
import post_delivery_agent
import ocr_agent
import supervisor
from config import ADMIN_API_KEY, GUEST_LOGIN, JWT_SECRET, JWT_TTL_S, LANGSMITH_TRACING, MODEL_SUPERVISOR, PAYMENT_WEBHOOK_SECRET, REDIS_URL, SWEEP_INTERVAL_S
from logger import get_logger, new_request_id, request_id_var
from models import DB_URL, init_db, mask_url
from schemas import Reply, Line

log = logging.getLogger("api")

async def run_sweeps_once() -> dict:
    return {"holds_released": await order_agent.sweep_expired(), "refunds_retried": await payment_agent.sweep_refund_due()}

async def _sweeper():
    while True:
        try:
            await run_sweeps_once()
        except Exception:
            log.exception("sweep failed")
        await asyncio.sleep(SWEEP_INTERVAL_S)

@asynccontextmanager
async def lifespan(_):
    if len(JWT_SECRET) < 32:
        raise RuntimeError("JWT_SECRET must be at least 32 characters")
    if any("change-me" in x for x in (ADMIN_API_KEY, PAYMENT_WEBHOOK_SECRET, JWT_SECRET)):
        log.warning("a secret in .env still has the example value (change-me...). Change it before real use.")
    log.info("startup db=%s redis=%s model=%s tracing=%s", mask_url(DB_URL), REDIS_URL, MODEL_SUPERVISOR, LANGSMITH_TRACING)
    await init_db()
    task = asyncio.create_task(_sweeper())
    yield
    task.cancel()
    log.info("shutdown")
    
_RID_OK = re.compile(r"^[A-Za-z0-9._-]{8,64}$")

class RequestLogMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        sent = dict(scope.get("headers") or []).get(b"x-request-id", b"").decode("latin-1")
        rid = sent if _RID_OK.match(sent) else new_request_id()
        scope.setdefault("state", {})["request_id"] = rid
        token = request_id_var.set(rid)
        t0, status = time.perf_counter(), 500

        async def send_with_id(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message = {**message, "headers": [*message.get("headers", []), (b"x-request-id", rid.encode())]}
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            log.log(logging.WARNING if status >= 500 else logging.INFO, "%s %s -> %s %dms", scope.get("method", "-"), scope.get("path", "-"), status, int((time.perf_counter() - t0) * 1000))
            request_id_var.reset(token)

app = FastAPI(lifespan=lifespan)
app.add_middleware(RequestLogMiddleware)

STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC, check_dir=False), name="static")

@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception):
    rid = getattr(request.state, "request_id", "-")
    log.error("unhandled error on %s %s request=%s", request.method, request.url.path, rid, exc_info=exc)
    return JSONResponse({"error": "internal error", "request_id": rid}, status_code=500)

def admin(x_admin_key: str = Header(default="")) -> None:
    if not hmac.compare_digest(x_admin_key.encode(), ADMIN_API_KEY.encode()):
        log.warning("admin key rejected")
        raise HTTPException(401, "bad admin key")

async def current_customer(authorization: str = Header(default="")) -> str:
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        log.warning("login rejected: no credentials sent")
        raise HTTPException(401, "missing bearer token")
    try:
        return auth.customer_from_token(token.strip())
    except auth.AuthError as e:
        log.warning("login rejected: %s", e)
        raise HTTPException(401, "invalid or expired token")

async def rate_limited(customer_id: str = Depends(current_customer)) -> str:
    if not await auth.allow(customer_id):
        log.warning("rate limit hit customer=%s", customer_id)
        raise HTTPException(429, "too many messages, slow down")
    return customer_id

@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(STATIC / "index.html")

@app.get("/health")
async def health():
    return {"ok": True}

class ChatIn(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    message: str = Field(min_length=1, max_length=1000)

@app.post("/chat", response_model=Reply)
async def chat(body: ChatIn, customer_id: str = Depends(rate_limited)):
    return await supervisor.chat(body.session_id, customer_id, body.message)

@app.post("/ocr/scan")
async def ocr_scan(file: UploadFile = File(...), customer_id: str = Depends(rate_limited)):
    allowed = {"image/jpeg", "image/png", "image/webp"}
    if file.content_type not in allowed:
        raise HTTPException(415, "Upload a JPG, PNG or WEBP image")
    content = await file.read(8 * 1024 * 1024 + 1)
    if not content:
        raise HTTPException(400, "The uploaded image is empty")
    if len(content) > 8 * 1024 * 1024:
        raise HTTPException(413, "Image must be 8 MB or smaller")
    try:
        return await ocr_agent.scan_and_match(content, file.content_type)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception as exc:
        log.exception("OCR scan failed")
        raise HTTPException(503, "Could not read this list. Try a clearer, well-lit photo.") from exc

class OCRAddIn(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    items: list[Line] = Field(min_length=1, max_length=50)

@app.post("/ocr/add", response_model=Reply)
async def ocr_add(body: OCRAddIn, customer_id: str = Depends(rate_limited)):
    try:
        return await supervisor.add_catalog_items(body.session_id, customer_id, body.items)
    except PermissionError as exc:
        raise HTTPException(403, str(exc))
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))

@app.get("/sessions/{session_id}/outbox")
async def outbox(session_id: str, customer_id: str = Depends(current_customer)):
    return {"messages": await supervisor.notices(session_id, customer_id)}

class PaymentEvent(BaseModel):
    order_id: UUID
    payment_ref: str
    amount: float
    event: Literal["paid", "failed"]

@app.post("/webhooks/payment")
async def payment_webhook(request: Request, x_signature: str = Header(default="")):
    raw = await request.body()
    expected = hmac.new(PAYMENT_WEBHOOK_SECRET.encode(), raw, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(x_signature.encode(), expected.encode()):
        log.warning("payment webhook rejected: bad signature (%d bytes)", len(raw))
        raise HTTPException(401, "bad signature")
    ev = PaymentEvent.model_validate_json(raw)
    return await supervisor.payment_event(ev.order_id, ev.payment_ref, ev.amount, ev.event)

class Approve(BaseModel):
    vendor_id: str | None = None
    qty: int | None = None

_GUEST_ID = re.compile(r"^guest_[a-f0-9]{24}$")

class GuestIn(BaseModel):
    customer_id: str | None = None

@app.post("/auth/guest")
async def guest_login(request: Request, body: GuestIn = GuestIn()):
    if not GUEST_LOGIN:
        raise HTTPException(404, "guest login is off")
    ip = request.client.host if request.client else "unknown"
    if not await auth.allow(f"guest-ip:{ip}"):
        log.warning("guest sign-in rate limit hit")
        raise HTTPException(429, "too many sign-ins, slow down")
    cid = body.customer_id if body.customer_id and _GUEST_ID.match(body.customer_id) else "guest_" + secrets.token_hex(12)
    return {"token": auth.make_token(cid), "customer_id": cid, "expires_in": JWT_TTL_S}

class DevToken(BaseModel):
    customer_id: str = Field(min_length=1, max_length=64)

@app.post("/admin/dev-token", dependencies=[Depends(admin)])
async def dev_token(body: DevToken):
    return {"token": auth.make_token(body.customer_id), "expires_in": JWT_TTL_S}

@app.get("/admin/proposals", dependencies=[Depends(admin)])
async def proposals():
    return await inventory_agent.list_pending()

@app.post("/admin/proposals/{pid}/approve", dependencies=[Depends(admin)])
async def approve(pid: int, body: Approve = Approve()):
    return await inventory_agent.approve(pid, body.vendor_id, body.qty)

@app.post("/admin/proposals/{pid}/reject", dependencies=[Depends(admin)])
async def reject(pid: int):
    return await inventory_agent.reject(pid)

@app.post("/admin/proposals/{pid}/receive", dependencies=[Depends(admin)])
async def receive(pid: int):
    return await inventory_agent.receive(pid)

@app.get("/admin/unmet-demand", dependencies=[Depends(admin)])
async def unmet_demand():
    return await inventory_agent.unmet_demand_report()

@app.get("/admin/claims", dependencies=[Depends(admin)])
async def claims():
    return await post_delivery_agent.list_open_human_claims()

@app.post("/admin/orders/{order_id}/delivered", dependencies=[Depends(admin)])
async def delivered(order_id: UUID):
    if not await post_delivery_agent.mark_delivered(order_id):
        raise HTTPException(404, "order not found")
    return {"ok": True}

@app.post("/admin/sessions/{session_id}/resume", dependencies=[Depends(admin)])
async def resume(session_id: str):
    return {"ok": await supervisor.release_handoff(session_id)}

@app.post("/admin/sweep", dependencies=[Depends(admin)])
async def sweep():
    return await run_sweeps_once()
