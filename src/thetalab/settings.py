from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="THETALAB_", env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./thetalab.db"
    # memory: run jobs in-process (single-process dev); redis: hand off to worker processes
    queue_backend: Literal["memory", "redis"] = "memory"
    redis_url: str = "redis://localhost:6379/0"
    max_attempts: int = 3
    reclaim_idle_ms: int = 60_000
    log_level: str = "INFO"
