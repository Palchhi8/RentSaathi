import os
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, model_validator


class Settings(BaseSettings):
    llm_api_key: str = Field(default="")
    gemini_api_key: Optional[str] = Field(default=None)
    llm_model: str = Field(default="gemini-2.5-flash")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def resolve_keys(self) -> "Settings":
        # If llm_api_key is empty, check gemini_api_key or os.environ
        if not self.llm_api_key:
            env_key = os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY") or self.gemini_api_key
            if env_key:
                self.llm_api_key = env_key
        return self


settings = Settings()
