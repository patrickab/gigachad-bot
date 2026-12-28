"""Registers the git repositories the user mounted with the factory, so that their setup form and board work at once."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from config import is_preview
from lib.factory_client.factory_cli import FactoryCallError, FactoryCliMissing, factory_actions, factory_call, validated
from lib.factory_client.generated_models import RegisteredRepositories
from lib.foundation.git import remembered_main_checkout
from lib.foundation.upstream import UpstreamContractError, UpstreamRequestFailed

if TYPE_CHECKING:
    from collections.abc import Iterable

log = logging.getLogger(__name__)

_FACTORY_ERRORS = (FactoryCallError, FactoryCliMissing, UpstreamContractError, UpstreamRequestFailed)


async def register(folders: Iterable[str]) -> bool:
    """Register the repositories *folders* lie in; False when it has to be tried again later. Other folders are skipped."""
    # A preview shares the user's real factory.
    if is_preview():
        return True
    try:
        checkouts = await asyncio.to_thread(_checkouts_of, set(folders))
        if not checkouts:
            return True
        registered = validated(RegisteredRepositories, await factory_call("repos.list", {}))
        new = checkouts - set(registered.repos)
        # A release older than the setup form refuses sessions in a registered repository without a `factory.yaml`.
        if new and "config.form" not in await factory_actions():
            return False
    except _FACTORY_ERRORS as exc:
        log.warning("The mounted repositories are not registered with the factory yet: %s", exc)
        return False
    for checkout in sorted(new):
        try:
            await factory_call("repos.add", {"repo": checkout})
            log.info("Registered the mounted repository %s with the factory", checkout)
        except _FACTORY_ERRORS as exc:
            log.warning("The mounted repository %s was not registered with the factory: %s", checkout, exc)
    return True


def _checkouts_of(folders: set[str]) -> set[str]:
    paths = (Path(folder).expanduser() for folder in folders)
    checkouts = (remembered_main_checkout(path) for path in paths if path.is_dir())
    # A submodule has its git dir in the superproject, so the path found for it is no checkout.
    return {str(checkout.resolve()) for checkout in checkouts if checkout is not None and (checkout / ".git").is_dir()}
