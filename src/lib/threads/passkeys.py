"""Passkeys of agents in Bitwarden and 1Password: each lies as JSON in the field `passkey` of an item of its own.

Not as the managers' own passkeys: their CLIs cannot store one, and 1Password's cannot read one.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import ConfigDict, SecretStr, ValidationError, field_serializer

from lib.foundation.upstream import ContractModel
from lib.threads.thread_secrets import SecretUnresolvable, fetch_reference, run_cli

Vault = Literal["bitwarden", "onePassword"]

FIELD = "passkey"
ONE_PASSWORD_VAULT = "gigachad"
"""Of its own, so that a service account can be limited to what agents may use."""
_BITWARDEN_SECURE_NOTE = 2
_BITWARDEN_HIDDEN_FIELD = 1


class Passkey(ContractModel):
    """A credential as Chrome's virtual authenticator takes and gives it; all but the site is base64."""

    model_config = ConfigDict(hide_input_in_errors=True)

    credential_id: str
    private_key: SecretStr
    rp_id: str
    user_handle: str

    @field_serializer("private_key", when_used="json")
    def _reveal(self, key: SecretStr) -> str:
        return key.get_secret_value()


def store(vault: Vault, passkey: Passkey) -> str:
    """Create an item for *passkey* and return the reference to it."""
    title = f"Agent passkey {passkey.rp_id}"
    value = passkey.model_dump_json(by_alias=True)
    # Through standard input: arguments of a process are visible to others
    if vault == "bitwarden":
        note = {
            "type": _BITWARDEN_SECURE_NOTE,
            "name": title,
            "secureNote": {"type": 0},
            "fields": [{"name": FIELD, "value": value, "type": _BITWARDEN_HIDDEN_FIELD}],
        }
        encoded = run_cli(["bw", "encode"], stdin=json.dumps(note))
        return f"bw://{_created_id(run_cli(['bw', 'create', 'item', '--nointeraction'], stdin=encoded))}/{FIELD}"
    item = {
        "title": title,
        "category": "SECURE_NOTE",
        "fields": [{"id": FIELD, "label": FIELD, "type": "CONCEALED", "value": value}],
    }
    created = run_cli(["op", "item", "create", "--vault", ONE_PASSWORD_VAULT, "--format", "json", "-"], stdin=json.dumps(item))
    return f"op://{ONE_PASSWORD_VAULT}/{_created_id(created)}/{FIELD}"


def _created_id(answer: str) -> str:
    try:
        return json.loads(answer)["id"]
    except (json.JSONDecodeError, KeyError, TypeError):
        # `from None`: the answer may hold the key
        raise SecretUnresolvable("The password manager did not say which item it created") from None


def fetch(reference: str) -> Passkey:
    try:
        value = fetch_reference(reference)
    except SecretUnresolvable:
        if not reference.startswith("bw://"):
            raise
        # bw reads a local copy, which lacks what another host stored since
        run_cli(["bw", "sync", "--nointeraction"])
        value = fetch_reference(reference)
    try:
        return Passkey.model_validate_json(value)
    except ValidationError:
        raise SecretUnresolvable(f"{reference} holds no passkey of an agent") from None


def require_usable(vault: Vault) -> None:
    """Raise `SecretUnresolvable` unless *vault* takes a new item now: a passkey the site knows must not get lost."""
    if vault == "onePassword":
        run_cli(["op", "vault", "get", ONE_PASSWORD_VAULT, "--format", "json"])
        return
    try:
        status = json.loads(run_cli(["bw", "status"]))["status"]
    except (json.JSONDecodeError, KeyError, TypeError):
        status = "unknown"
    if status != "unlocked":
        raise SecretUnresolvable(f"Bitwarden is {status} on the server: log in with bw and set BW_SESSION")
