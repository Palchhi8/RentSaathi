import os
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, model_validator


class Settings(BaseSettings):
    llm_api_key: str = Field(default="")
    gemini_api_key: Optional[str] = Field(default=None)
    llm_model: str = Field(default="gemini-2.5-flash")
    jwt_secret: str = Field(default="rentsaathi_jwt_secret_dev_key_change_in_prod")
    bot_api_key: str = Field(default="")
    telegram_bot_token: str = Field(default="")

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
        if not self.jwt_secret:
            self.jwt_secret = os.getenv("JWT_SECRET", "rentsaathi_jwt_secret_dev_key_change_in_prod")
        if not self.bot_api_key:
            self.bot_api_key = os.getenv("BOT_API_KEY", "")
        if not self.telegram_bot_token:
            self.telegram_bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
        return self


settings = Settings()
