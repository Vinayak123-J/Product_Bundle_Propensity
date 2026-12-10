"""AI Assistant chat and history endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query

from bundle_propensity.api.auth import AuthenticatedUser, require_current_user
from bundle_propensity.api.dependencies import get_assistant_service, get_chat_repository
from bundle_propensity.api.schemas.assistant import (
    AssistantChatRequest,
    AssistantChatResponse,
)
from bundle_propensity.assistant import AssistantService
from bundle_propensity.db import ChatHistoryRepository

router = APIRouter(prefix="/assistant", tags=["Assistant"])


@router.post("/chat", response_model=AssistantChatResponse)
def assistant_chat(
    payload: AssistantChatRequest,
    current_user: AuthenticatedUser = Depends(require_current_user),
    assistant: AssistantService = Depends(get_assistant_service),
) -> AssistantChatResponse:
    if not payload.message.strip() and payload.confirm_draft is None:
        raise HTTPException(status_code=422, detail="Provide a message or a draft confirmation.")
    result = assistant.chat(
        username=current_user.username,
        message=payload.message,
        session_id=payload.session_id,
        confirm_draft=payload.confirm_draft,
    )
    return AssistantChatResponse(**result)


@router.get("/history")
def assistant_history(
    session_id: str = Query(..., min_length=1, max_length=64),
    limit: int = Query(50, ge=1, le=200),
    current_user: AuthenticatedUser = Depends(require_current_user),
    chat_repo: ChatHistoryRepository = Depends(get_chat_repository),
):
    if not chat_repo.store.is_connected:
        return {"session_id": session_id, "messages": []}
    messages = chat_repo.get_session_messages(
        username=current_user.username, session_id=session_id, limit=limit
    )
    return {"session_id": session_id, "messages": messages}


@router.get("/sessions")
def assistant_sessions(
    limit: int = Query(20, ge=1, le=50),
    current_user: AuthenticatedUser = Depends(require_current_user),
    chat_repo: ChatHistoryRepository = Depends(get_chat_repository),
):
    if not chat_repo.store.is_connected:
        return {"sessions": []}
    return {"sessions": chat_repo.list_sessions(username=current_user.username, limit=limit)}
