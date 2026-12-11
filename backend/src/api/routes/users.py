from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.api.deps import get_current_user, require_role
from src.db.session import get_db
from src.models.user import User
from src.schemas.user import UserRead

router = APIRouter(tags=["Users"])


@router.get("/users/me", response_model=UserRead)
def read_me(current_user: User = Depends(get_current_user)):
    return current_user


@router.get("/admin/users", response_model=list[UserRead])
def list_users(
    db: Session = Depends(get_db),
    _admin: User = Depends(require_role("admin")),
):
    return db.scalars(select(User).order_by(User.id)).all()