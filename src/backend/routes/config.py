"""`/api/config`: the login's model defaults and host-only capabilities. `/api/settings`: the user's settings."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from backend.identity import RequestIdentity, get_request_identity
from lib.host_programs.neovim_session import is_neovim_installed
from lib.machine_sync.settings_sync import SettingChange, receive
from lib.model_access.model_provider_store import ModelProviderStore
from lib.storage.postgres_pool import get_postgres_pool
from lib.storage.user_settings import UserSettings, UserSettingsStore

from .deps import get_model_provider_store, get_user_settings

router = APIRouter(prefix="/api", tags=["config"])


class BackendConfig(BaseModel):
    """The stored model defaults and what this login may use."""

    small_model: str
    vision_model: str
    host_access: bool
    neovim_available: bool


@router.get("/config", response_model=BackendConfig)
def get_config(
    store: ModelProviderStore = Depends(get_model_provider_store),
    identity: RequestIdentity = Depends(get_request_identity),
) -> dict:
    return {
        **store.load_defaults(),
        "host_access": identity.has_host_access,
        "neovim_available": identity.has_host_access and is_neovim_installed(),
    }


@router.get("/settings", response_model=UserSettings, response_model_exclude_none=True)
def get_settings(store: UserSettingsStore = Depends(get_user_settings)) -> UserSettings:
    """Only the settings the user has set."""
    return store.load()


@router.patch("/settings", response_model=UserSettings, response_model_exclude_none=True)
def update_settings(changes: UserSettings, store: UserSettingsStore = Depends(get_user_settings)) -> UserSettings:
    """Set the settings `changes` names; null resets one."""
    return store.update(changes)


@router.post("/settings/sync")
def sync_settings(
    changes: dict[str, SettingChange], identity: RequestIdentity = Depends(get_request_identity)
) -> dict[str, SettingChange]:
    """Take over what another host of the user has newer and answer what this one has newer."""
    return receive(get_postgres_pool(), identity.user_id, changes)
