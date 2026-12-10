"""Authentication and user account endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status

from bundle_propensity.api.auth import (
    AuthenticatedUser,
    create_access_token,
    require_admin,
    require_current_user,
)
from bundle_propensity.api.dependencies import get_app_settings, get_user_repository
from bundle_propensity.api.schemas.auth import (
    LoginRequest,
    LoginResponse,
    UserCreateRequest,
    UserResponse,
)
from bundle_propensity.config import Settings
from bundle_propensity.db import UserRepository

router = APIRouter(prefix="/auth", tags=["Auth"])


@router.post("/login", response_model=LoginResponse)
def login(
    payload: LoginRequest,
    user_repo: UserRepository = Depends(get_user_repository),
    settings: Settings = Depends(get_app_settings),
) -> LoginResponse:
    user = user_repo.authenticate(payload.username, payload.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )
    token = create_access_token(
        username=user["username"],
        role=user["role"],
        secret=settings.auth_secret,
        ttl_seconds=settings.auth_token_ttl_seconds,
    )
    return LoginResponse(
        access_token=token,
        expires_in=settings.auth_token_ttl_seconds,
        user=UserResponse(
            username=user["username"],
            role=user["role"],
            is_active=user.get("is_active", True),
        ),
    )


@router.get("/me", response_model=UserResponse)
def current_user_info(
    current_user: AuthenticatedUser = Depends(require_current_user),
) -> UserResponse:
    return UserResponse(username=current_user.username, role=current_user.role, is_active=True)


@router.post("/users", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def create_user_account(
    payload: UserCreateRequest,
    _admin: AuthenticatedUser = Depends(require_admin),
    user_repo: UserRepository = Depends(get_user_repository),
) -> UserResponse:
    created = user_repo.create_user(
        username=payload.username,
        password=payload.password,
        role=payload.role,
    )
    return UserResponse(
        username=created["username"],
        role=created["role"],
        is_active=created.get("is_active", True),
    )
