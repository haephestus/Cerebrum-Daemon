"""Canonical user feature checks."""

from features.user.api.routes import user_router
from features.user.api.routes_org import org_router
from features.user.auth.password_inator import hash_password
from features.user.models.config import UserConfig
from features.user.repository.users import UsersMixin
from features.user.service.config import ConfigManager
from features.user.service.context import get_current_user_id


def test_user_canonical_owners():
    for obj, owner in (
        (UserConfig, "features.user.models.config"),
        (ConfigManager, "features.user.service.config"),
        (get_current_user_id, "features.user.service.context"),
        (hash_password, "features.user.auth.password_inator"),
        (UsersMixin, "features.user.repository.users"),
    ):
        assert obj.__module__ == owner
    assert len(user_router.routes) == 23
    assert len(org_router.routes) == 7
