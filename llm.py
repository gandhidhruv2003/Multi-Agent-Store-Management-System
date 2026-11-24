from langchain_groq import ChatGroq
from config import AGENT_MODELS, GROQ_API_KEY, LLM_MAX_TOKENS, LLM_TEMPERATURE
from logger import get_logger
from schemas import AgentName

log = get_logger(__name__)

_cache: dict[tuple, ChatGroq] = {}

def get_llm(agent: AgentName) -> ChatGroq:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY missing in .env")
    model = AGENT_MODELS[agent.value]
    key = (model, GROQ_API_KEY, LLM_TEMPERATURE, LLM_MAX_TOKENS)
    if key not in _cache:
        _cache[key] = ChatGroq(model=model, temperature=LLM_TEMPERATURE, max_tokens=LLM_MAX_TOKENS, api_key=GROQ_API_KEY)
        log.info("llm client ready agent=%s model=%s", agent.value, model)
    return _cache[key]
