from typing import Optional

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import User

DEFAULT_EMAIL = "demo@vectorverse.local"
DEFAULT_USERNAME = "demo"


def find_default_user(db: Session) -> Optional[User]:
    return db.scalar(select(User).where(User.email == DEFAULT_EMAIL))


def get_default_user(db: Session) -> User:
    """Return the temporary demo user, creating it on first use.

    TEMPORARY: replaced by real authentication in a later phase.
    """
    user = find_default_user(db)
    if user is not None:
        return user
    try:
        user = User(email=DEFAULT_EMAIL, username=DEFAULT_USERNAME)
        db.add(user)
        db.commit()
        db.refresh(user)
        return user
    except IntegrityError:
        # Two requests created it at the same moment: use the winner's row.
        db.rollback()
        user = find_default_user(db)
        if user is None:
            raise
        return user