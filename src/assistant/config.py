from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"


class LLMTier(BaseModel):
    model: str
    display_name: str
    rpm_limit: int = 0  # 0 = unlimited
    rpd_limit: int = 0


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API keys
    groq_api_key: str = ""
    gemini_api_key: str = ""
    tavily_api_key: str = ""

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "llama3.1:8b"  # Change to qwen2.5:14b or larger on target system
    ollama_embed_model: str = "nomic-embed-text"

    # Redis
    redis_url: str = "redis://localhost:6379"

    # Assistant
    assistant_name: str = "Jarvis"
    log_level: str = "INFO"

    # Paths
    data_dir: Path = DATA_DIR
    db_path: Path = Field(default_factory=lambda: DATA_DIR / "assistant.db")

    # Memory
    max_conversation_messages: int = 50
    memory_search_limit: int = 5
    embedding_model: str = "nomic-embed-text"
    embedding_dimensions: int = 768

    # LLM tiers (ordered by preference)
    @property
    def llm_tiers(self) -> list[LLMTier]:
        tiers = []
        if self.groq_api_key:
            tiers.append(
                LLMTier(
                    model="groq/llama-3.3-70b-versatile",
                    display_name="Groq Llama 70B",
                    rpm_limit=30,
                    rpd_limit=14400,
                )
            )
        if self.gemini_api_key:
            tiers.append(
                LLMTier(
                    model="gemini/gemini-2.5-flash",
                    display_name="Gemini 2.5 Flash",
                    rpm_limit=10,
                    rpd_limit=250,
                )
            )
            tiers.append(
                LLMTier(
                    model="gemini/gemini-2.5-pro",
                    display_name="Gemini 2.5 Pro",
                    rpm_limit=5,
                    rpd_limit=100,
                )
            )
        # Local fallback always available
        tiers.append(
            LLMTier(
                model=f"ollama/{self.ollama_chat_model}",
                display_name=f"Ollama {self.ollama_chat_model}",
            )
        )
        return tiers

    @property
    def default_model(self) -> str:
        return self.llm_tiers[0].model


settings = Settings()
