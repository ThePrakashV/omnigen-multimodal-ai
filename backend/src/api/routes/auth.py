import logging

from fastapi import APIRouter, Depends, Request
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.core.config import get_settings
from src.core.exceptions import BadRequestError, ConflictError, UnauthorizedError
from src.core.security import create_access_token, hash_password, verify_password
from src.db.session import get_db
from src.models.user import User
from src.schemas.user import Token, UserCreate, UserRead
from src.security import events
from src.security.guard import FINDINGS
from src.security.ratelimit import SlidingWindowLimiter
from src.security.validator import MODE_OFF

logger = logging.getLogger("omnigen.auth")

router = APIRouter(prefix="/auth", tags=["Auth"])

KIND_LOGIN_LIMITED = "login_limited"

_login_limiter: SlidingWindowLimiter | None = None
_login_limiter_key: tuple[int, float] | None = None


def reset_login_limiter() -> None:
    """Forget all login attempts (used by tests)."""
    global _login_limiter, _login_limiter_key
    _login_limiter = None
    _login_limiter_key = None


def _get_login_limiter() -> SlidingWindowLimiter | None:
    """None = no limit (security mode "off", or the maximum is 0)."""
    global _login_limiter, _login_limiter_key
    settings = get_settings()
    if settings.security_mode == MODE_OFF or settings.security_login_max_attempts < 1:
        return None
    key = (settings.security_login_max_attempts, settings.security_login_window_seconds)
    if _login_limiter is None or _login_limiter_key != key:
        _login_limiter = SlidingWindowLimiter(*key)
        _login_limiter_key = key
    return _login_limiter


@router.post("/register", response_model=UserRead, status_code=201)
def register(payload: UserCreate, db: Session = Depends(get_db)):
    email = payload.email.lower()

    if db.scalar(select(User).where(User.email == email)):
        raise ConflictError("Email already registered")

    role = "admin" if email == get_settings().admin_email.lower() else "user"
    user = User(
        email=email,
        full_name=payload.full_name.strip(),
        hashed_password=hash_password(payload.password),
        role=role,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise ConflictError("Email already registered")
    db.refresh(user)

    logger.info("User registered: id=%s role=%s", user.id, user.role)
    return user


@router.post("/login", response_model=Token)
def login(
    request: Request,
    form: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    # Phase 26: slow down password guessing. A successful login clears the count.
    limiter = _get_login_limiter()
    address = request.client.host if request.client else "-"
    attempt_key = f"{address}|{form.username.lower()}"
    if limiter is not None:
        decision = limiter.allow(attempt_key)
        if not decision.allowed:
            FINDINGS.labels(kind=KIND_LOGIN_LIMITED, action="blocked").inc()
            events.emit(None, KIND_LOGIN_LIMITED, "blocked", "-")
            logger.warning("Login rate limit reached")
            wait = decision.retry_after_seconds
            raise BadRequestError(
                f"Too many login attempts. Try again in {wait} seconds.",
                details={"reason": KIND_LOGIN_LIMITED, "retry_after_seconds": wait},
            )

    # OAuth2 form field is called "username"; we use the email there
    user = db.scalar(select(User).where(User.email == form.username.lower()))

    if (
        user is None
        or not user.is_active
        or not verify_password(form.password, user.hashed_password)
    ):
        logger.warning("Failed login attempt")
        raise UnauthorizedError("Incorrect email or password")

    if limiter is not None:
        limiter.reset(attempt_key)
    token = create_access_token(subject=str(user.id), role=user.role)
    logger.info("User logged in: id=%s", user.id)
    return Token(access_token=token)