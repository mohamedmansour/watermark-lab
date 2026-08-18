from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4_000)
    secret_key: str = Field(min_length=1, max_length=512)
    max_tokens: int = Field(default=96, ge=1, le=256)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)

    @field_validator("prompt", "secret_key")
    @classmethod
    def reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class GenerateResponse(BaseModel):
    text: str
    model: str
    generated_tokens: int
    elapsed_seconds: float
    green_fraction: float
    logit_bias: float
    temperature: float
    top_p: float
    key_fingerprint: str


class DetectRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)
    secret_key: str = Field(min_length=1, max_length=512)

    @field_validator("text", "secret_key")
    @classmethod
    def reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class TokenResult(BaseModel):
    index: int
    text: str
    token_id: int
    analyzed: bool
    is_green: bool
    detail: str


class DetectResponse(BaseModel):
    detected: bool
    z_score: float
    p_value: float
    confidence: float
    observed_green_ratio: float
    expected_green_ratio: float
    analyzed_tokens: int
    green_tokens: int
    threshold: float
    key_fingerprint: str
    tokens: list[TokenResult]
