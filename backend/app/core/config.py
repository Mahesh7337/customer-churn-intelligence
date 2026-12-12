from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

INSECURE_PLACEHOLDER_SECRETS = {
    "dev-frontend-api-key-change-me",
    "dev-admin-api-key-change-me",
    "test-api-key",
    "test-admin-key",
    "changeme",
    "secret",
}


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(..., min_length=1, alias="DATABASE_URL")
    api_key: str = Field(..., min_length=1, alias="API_KEY")
    admin_api_key: str = Field(..., min_length=1, alias="ADMIN_API_KEY")
    model_dir: Path = Field(default=Path("./artifacts"), alias="MODEL_DIR")
    config_dir: Path = Field(default=Path("./config"), alias="CONFIG_DIR")
    data_path: Path = Field(
        default=Path("./data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"),
        alias="DATA_PATH",
    )
    cors_origins: str = Field(
        default="http://localhost:8501,http://127.0.0.1:8501",
        alias="CORS_ORIGINS",
    )
    environment: str = Field(default="Development", alias="ENVIRONMENT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    require_external_db: bool = Field(default=False, alias="REQUIRE_EXTERNAL_DB")
    max_request_body_bytes: int = Field(
        default=6 * 1024 * 1024, gt=0, alias="MAX_REQUEST_BODY_BYTES"
    )
    enable_api_docs: bool | None = Field(default=None, alias="ENABLE_API_DOCS")
    # Default display risk bands (editable assumptions documented in config/config.yaml & app_settings)
    risk_medium_cutoff: float = Field(default=0.30, gt=0.0, lt=1.0, alias="RISK_MEDIUM_CUTOFF")
    risk_high_cutoff: float = Field(default=0.60, gt=0.0, lt=1.0, alias="RISK_HIGH_CUTOFF")

    @field_validator("database_url", "api_key", "admin_api_key")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        """Ensure critical configuration secrets and connection strings are non-empty."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Configuration value must not be blank.")
        return cleaned

    @field_validator("database_url")
    @classmethod
    def normalize_database_url(cls, value: str) -> str:
        """Normalize postgres:// and postgresql:// URIs to use the installed psycopg v3 driver."""
        if value.startswith("postgres://"):
            return "postgresql+psycopg://" + value[len("postgres://") :]
        if value.startswith("postgresql://"):
            return "postgresql+psycopg://" + value[len("postgresql://") :]
        return value

    @model_validator(mode="after")
    def validate_risk_cutoffs_and_prod_security(self) -> "Settings":
        """Validate risk thresholds and enforce strict secret/CORS/DB checks in Production."""
        if self.risk_medium_cutoff >= self.risk_high_cutoff:
            raise ValueError(
                "RISK_MEDIUM_CUTOFF must be strictly less than RISK_HIGH_CUTOFF."
            )
        if self.require_external_db and self.database_url.lower().startswith("sqlite"):
            raise ValueError(
                "SQLite is disallowed when REQUIRE_EXTERNAL_DB=true; provide an external PostgreSQL DATABASE_URL."
            )
        if self.is_production:
            for key_name, val in (("API_KEY", self.api_key), ("ADMIN_API_KEY", self.admin_api_key)):
                if len(val) < 16 or val.lower() in INSECURE_PLACEHOLDER_SECRETS:
                    raise ValueError(
                        f"{key_name} must be a non-placeholder secret (>= 16 chars) in Production."
                    )
            if self.api_key == self.admin_api_key:
                raise ValueError("API_KEY and ADMIN_API_KEY must be distinct in Production.")
            if "*" in self.cors_origin_list:
                raise ValueError("Wildcard '*' CORS_ORIGINS is not allowed in Production.")
            if "change_me_strong_password" in self.database_url:
                raise ValueError("DATABASE_URL contains an insecure placeholder password.")
        return self

    @property
    def is_production(self) -> bool:
        """Return True when running in Production environment mode."""
        return self.environment.strip().lower() == "production"

    @property
    def docs_enabled(self) -> bool:
        """Enable OpenAPI /docs by default in Dev/Test; require opt-in in Production."""
        if self.enable_api_docs is not None:
            return bool(self.enable_api_docs)
        return not self.is_production

    @property
    def cors_origin_list(self) -> List[str]:
        """Parse comma-separated CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
