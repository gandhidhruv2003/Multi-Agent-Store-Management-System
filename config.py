import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL").strip()
REDIS_URL = os.getenv("REDIS_URL").strip()
CATALOG_TTL_S = int(os.getenv("CATALOG_TTL_S"))
SESSION_TTL_S = int(os.getenv("SESSION_TTL_S"))
IDEMPOTENCY_TTL_S = int(os.getenv("IDEMPOTENCY_TTL_S"))
DB_ECHO = os.getenv("DB_ECHO").strip().lower() in {"1", "true", "yes", "on"}
DB_POOL_SIZE = int(os.getenv("DB_POOL_SIZE"))
DB_MAX_OVERFLOW = int(os.getenv("DB_MAX_OVERFLOW"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS"))
GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS"))
MODEL_SUPERVISOR = os.getenv("MODEL_SUPERVISOR").strip()
MODEL_ORDER = os.getenv("MODEL_ORDER").strip()
MODEL_INVENTORY = os.getenv("MODEL_INVENTORY").strip()
MODEL_PAYMENT = os.getenv("MODEL_PAYMENT").strip()
MODEL_POST_DELIVERY = os.getenv("MODEL_POST_DELIVERY").strip()
MODEL_OCR = os.getenv("MODEL_OCR", "meta-llama/llama-4-scout-17b-16e-instruct").strip()
AGENT_MODELS = {
    "supervisor": MODEL_SUPERVISOR,
    "order_placement": MODEL_ORDER,
    "inventory_management": MODEL_INVENTORY,
    "payment": MODEL_PAYMENT,
    "post_delivery": MODEL_POST_DELIVERY,
    "ocr": MODEL_OCR,
}
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING").strip().lower() in {"1", "true", "yes", "on"}
LANGSMITH_API_KEY = (os.getenv("LANGSMITH_API_KEY") or "").strip()
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT").strip()
DEFAULT_REORDER_QTY = int(os.getenv("DEFAULT_REORDER_QTY"))
MAX_ITEM_QTY = int(os.getenv("MAX_ITEM_QTY"))
RESERVATION_TTL_MINUTES = int(os.getenv("RESERVATION_TTL_MINUTES"))
REJECT_COOLDOWN_HOURS = int(os.getenv("REJECT_COOLDOWN_HOURS"))
CLAIM_WINDOW_HOURS = int(os.getenv("CLAIM_WINDOW_HOURS"))
MAX_AUTO_REFUND_AMOUNT = float(os.getenv("MAX_AUTO_REFUND_AMOUNT"))
CLAIMS_PER_30D_LIMIT = int(os.getenv("CLAIMS_PER_30D_LIMIT"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD"))
LLM_TIMEOUT_S = int(os.getenv("LLM_TIMEOUT_S"))
PAYMENT_WEBHOOK_SECRET = os.getenv("PAYMENT_WEBHOOK_SECRET").strip()
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY").strip()
SWEEP_INTERVAL_S = int(os.getenv("SWEEP_INTERVAL_S"))
SESSION_LOCK_TTL_S = int(os.getenv("SESSION_LOCK_TTL_S"))
LLM_MAX_CONCURRENCY = int(os.getenv("LLM_MAX_CONCURRENCY"))
REDIS_TIMEOUT_S = float(os.getenv("REDIS_TIMEOUT_S"))
REDIS_RETRY_S = int(os.getenv("REDIS_RETRY_S"))
JWT_SECRET = os.getenv("JWT_SECRET").strip()
JWT_TTL_S = int(os.getenv("JWT_TTL_S"))
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN"))
MAX_ORDER_VALUE = float(os.getenv("MAX_ORDER_VALUE"))
LOG_DIR = os.getenv("LOG_DIR").strip()
LOG_LEVEL = os.getenv("LOG_LEVEL").strip().upper()
LOG_MAX_MB = float(os.getenv("LOG_MAX_MB"))
LOG_BACKUPS = int(os.getenv("LOG_BACKUPS"))
LOG_CONSOLE = os.getenv("LOG_CONSOLE").strip().lower() in {"1", "true", "yes", "on"}
GUEST_LOGIN = bool(os.getenv("GUEST_LOGIN"))