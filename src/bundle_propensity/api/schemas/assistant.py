"""Schemas for the grounded AI Assistant chat API."""

from typing import Any

from pydantic import BaseModel, Field


class AssistantChatRequest(BaseModel):
    message: str = Field(default="", max_length=2000)
    session_id: str | None = Field(default=None, max_length=64)
    confirm_draft: dict[str, Any] | None = None


class AssistantChatResponse(BaseModel):
    session_id: str
    reply: str
    evidence_used: list[dict[str, Any]]
    pending_draft: dict[str, Any] | None = None
    saved_bundle: dict[str, Any] | None = None
    provider_used: str
