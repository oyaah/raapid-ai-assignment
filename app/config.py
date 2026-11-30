import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "app" / "corpus"


def load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


@dataclass(frozen=True)
class Settings:
    llm_backend: str = "offline"
    offline_fault: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4.1-mini"
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 3
    llm_max_tokens: int = 2048
    llm_token_param: str = "max_tokens"
    llm_temperature: str = "0"
    llm_reasoning_effort: str = ""
    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0
    prompt_version: str = "v2"
    top_k: int = 5
    min_retrieval_score: float = 0.10
    relative_score_floor: float = 0.3
    strong_retrieval_score: float = 0.35
    max_context_tokens: int = 1500
    chunk_target_tokens: int = 120
    chunk_overlap_sentences: int = 1
    tool_timeout_s: float = 2.0
    max_tool_rounds: int = 3
    max_repairs: int = 2
    review_threshold: float = 0.75

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        env = os.environ
        return cls(
            llm_backend=env.get("LLM_BACKEND", cls.llm_backend),
            offline_fault=env.get("OFFLINE_FAULT", cls.offline_fault),
            llm_base_url=env.get("LLM_BASE_URL", cls.llm_base_url),
            llm_api_key=env.get("LLM_API_KEY", cls.llm_api_key),
            llm_model=env.get("LLM_MODEL", cls.llm_model),
            llm_timeout_s=float(env.get("LLM_TIMEOUT_S", cls.llm_timeout_s)),
            llm_max_retries=int(env.get("LLM_MAX_RETRIES", cls.llm_max_retries)),
            llm_max_tokens=int(env.get("LLM_MAX_TOKENS", cls.llm_max_tokens)),
            llm_token_param=env.get("LLM_TOKEN_PARAM", cls.llm_token_param),
            llm_temperature=env.get("LLM_TEMPERATURE", cls.llm_temperature),
            llm_reasoning_effort=env.get("LLM_REASONING_EFFORT", cls.llm_reasoning_effort),
            price_in_per_m=float(env.get("PRICE_IN_PER_M", cls.price_in_per_m)),
            price_out_per_m=float(env.get("PRICE_OUT_PER_M", cls.price_out_per_m)),
            prompt_version=env.get("PROMPT_VERSION", cls.prompt_version),
            tool_timeout_s=float(env.get("TOOL_TIMEOUT_S", cls.tool_timeout_s)),
        )
