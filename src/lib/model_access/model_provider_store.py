"""User-managed model providers, each a selector prefix and its model names."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Any, TypeGuard

import yaml

from config import MODEL_DEFAULT_KEYS, TEST_MODEL
from lib.model_access import pi_models
from lib.storage.data_store import DataStore, StorageNotFoundError, create_text, overwrite_text, read_text
from lib.storage.storage_namespace import MODEL

FACTORY_CONFIG = Path(__file__).resolve().parents[3] / "factory.yaml"
MODEL_PROVIDERS_FILE = "model-providers.yaml"
MODEL_DEFAULTS_FILE = "model-defaults.yaml"
MODEL_TAB_ORDER_FILE = "model-tab-order.yaml"

# Seeds a first editable catalog of provider shells only. Models are the
# user's choice: an empty list keeps a provider out of the model selector
# while still offering it under Providers / Models. Ollama remains dynamic.
DEFAULT_PROVIDERS = {
    "Gemini": {"provider_id": "gemini", "models": []},
    "DeepSeek": {"provider_id": "deepseek", "models": []},
    "OpenRouter": {"provider_id": "openrouter", "models": []},
}
OPENAI_PROVIDER = {"provider_id": "openai", "models": ["gpt-5.6"]}
# Seed values only: the user picks real models in the model selector, and those are authoritative.
DEFAULT_MODEL_DEFAULTS = dict.fromkeys(MODEL_DEFAULT_KEYS, TEST_MODEL)

# Before Pi the gateway row was labelled `OMP` and sourced `omp`, in older catalogs one row per login
# ("OMP · Anthropic"). The store rewrites such rows once into the single Pi row; their selectors stay as stored.
LEGACY_SOURCE = "omp"
LEGACY_LABEL = "OMP"
# Defaults no longer kept: the chat and sandbox models (now the user's most recently used model), their pre-Pi
# name `omp_model` and the old memory system's extraction model. Loading drops them once, keeping the other defaults.
LEGACY_DEFAULT_KEYS = ("default_model", "sandbox_model", "omp_model", "memory_model")
# Before Pi a provider's selector prefix was stored as `litellm_id`. Loading rewrites it once as `provider_id`.
LEGACY_PROVIDER_ID_KEY = "litellm_id"
PROVIDER_ID_KEY = "provider_id"


def providers_for_ui(providers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The stored catalog plus the OpenAI default when `OPENAI_API_KEY` is set, and in a preview the factory's models."""
    providers = _with_preview_models(providers)
    if os.environ.get("OPENAI_API_KEY") and "OpenAI" not in providers:
        return {**providers, "OpenAI": OPENAI_PROVIDER}
    return providers


def _with_preview_models(providers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """*providers*, in a preview with the models of `factory.yaml` in the Pi row: its copied data may name none to pick."""
    if not os.environ.get("GIGACHAD_PREVIEW_MODEL"):
        return providers
    tiers = yaml.safe_load(FACTORY_CONFIG.read_text(encoding="utf-8"))["settings"]["models"]
    row = providers.get(pi_models.PROVIDER_LABEL, {"provider_id": pi_models.LITELLM_ID, "models": [], "source": pi_models.SOURCE})
    return {**providers, pi_models.PROVIDER_LABEL: {**row, "models": list(dict.fromkeys([*row["models"], *tiers.values()]))}}


def _migrated_providers(providers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]] | None:
    """*providers* with every legacy gateway row merged into the Pi row, in place of the first; None without one."""
    legacy = [provider for provider in providers.values() if provider.get("source") == LEGACY_SOURCE]
    if not legacy:
        return None
    models: list[str] = []
    for provider in legacy:
        models.extend(model for model in provider["models"] if model not in models)
    pi_row = {"provider_id": legacy[0]["provider_id"], "models": models, "source": pi_models.SOURCE}
    migrated: dict[str, dict[str, Any]] = {}
    for label, provider in providers.items():
        if provider.get("source") != LEGACY_SOURCE:
            migrated[label] = provider
        elif pi_models.PROVIDER_LABEL not in migrated:
            migrated[pi_models.PROVIDER_LABEL] = pi_row
    return migrated


def _is_nonempty_string(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def _nonempty(value: object, message: str) -> str:
    """*value* stripped, ValueError(*message*) unless it is a non-empty string."""
    if not _is_nonempty_string(value):
        raise ValueError(message)
    return value.strip()


def _labels(order: object, message: str) -> list[str]:
    if not isinstance(order, list):
        raise ValueError(message)
    return [_nonempty(label, message) for label in order]


def _checked_defaults(defaults: object) -> dict[str, str]:
    if not isinstance(defaults, dict) or set(defaults) != set(DEFAULT_MODEL_DEFAULTS):
        raise ValueError("All default model values are required")
    return {key: _nonempty(value, "Default models must be non-empty strings") for key, value in defaults.items()}


def _migrated_defaults(defaults: object) -> dict[str, Any] | None:
    """*defaults* without the legacy keys, None when there is nothing to migrate."""
    if not isinstance(defaults, dict) or not any(key in defaults for key in LEGACY_DEFAULT_KEYS):
        return None
    return {key: value for key, value in defaults.items() if key not in LEGACY_DEFAULT_KEYS}


def _current_defaults(stored: object) -> dict[str, str]:
    """Every current default: its value in *stored* where that is usable, else the shipped one."""
    values = stored if isinstance(stored, dict) else {}
    return {
        key: values[key] if _is_nonempty_string(values.get(key)) else shipped for key, shipped in DEFAULT_MODEL_DEFAULTS.items()
    }


def _renamed_provider_ids(data: object) -> dict[str, Any] | None:
    """*data* with every legacy `litellm_id` key renamed in place, None when there is nothing to migrate."""
    if not isinstance(data, dict) or not any(isinstance(raw, dict) and LEGACY_PROVIDER_ID_KEY in raw for raw in data.values()):
        return None
    return {
        label: {PROVIDER_ID_KEY if key == LEGACY_PROVIDER_ID_KEY else key: value for key, value in raw.items()}
        if isinstance(raw, dict) and PROVIDER_ID_KEY not in raw
        else raw
        for label, raw in data.items()
    }


@dataclass
class Provider:
    """One catalog entry: a selector prefix, its model names, and an optional origin marker."""

    provider_id: str
    models: list[str]
    # Where the models came from (today only `pi_models.SOURCE`, the gateway row), so the browser can group provider rows.
    # Absent for hand-entered providers, so existing catalogs round-trip byte-wise.
    source: str | None = None

    @classmethod
    def from_raw(cls, label: str, raw: object) -> Provider:
        if not isinstance(raw, dict):
            raise ValueError(f"Provider '{label}' must be a mapping")
        provider_id = _nonempty(raw.get(PROVIDER_ID_KEY), f"Provider '{label}' needs a provider id without '/'")
        if "/" in provider_id:
            raise ValueError(f"Provider '{label}' needs a provider id without '/'")
        models = raw.get("models")
        if not isinstance(models, list):
            raise ValueError(f"Provider '{label}' needs a list of non-empty model names")
        cleaned = [_nonempty(model, f"Provider '{label}' needs a list of non-empty model names").lstrip("/") for model in models]
        if len(cleaned) != len(set(cleaned)):
            raise ValueError(f"Provider '{label}' contains duplicate models")
        source = raw.get("source")
        return cls(provider_id, cleaned, None if source is None else _nonempty(source, f"Provider '{label}' has an invalid source"))

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if key != "source" or value}


def _validate(data: object) -> dict[str, dict[str, Any]]:
    if not isinstance(data, dict):
        raise ValueError("Provider catalog must be a mapping of labels to providers")
    result: dict[str, dict[str, Any]] = {}
    for label, provider in data.items():
        key = _nonempty(label, "Provider labels must be non-empty strings")
        result[key] = Provider.from_raw(label, provider).to_dict()
    return result


def is_valid_document(filename: str, text: str) -> bool:
    """Whether *text* has exactly the form this version saves as its file *filename*, needing no migration or fill-in."""
    try:
        data = yaml.safe_load(text)
        if filename == MODEL_PROVIDERS_FILE:
            _validate(data or {})
        elif filename == MODEL_DEFAULTS_FILE:
            _checked_defaults(data)
        elif filename == MODEL_TAB_ORDER_FILE:
            _labels(data or [], "Tab order must be a list of non-empty labels")
        else:
            return False
    except (ValueError, yaml.YAMLError):
        return False
    return True


class ModelProviderStore:
    """Persists the editable provider catalog, defaults and tab order in the ``model`` namespace."""

    def __init__(self, store: DataStore) -> None:
        self._store = store

    def _load_yaml(self, filename: str, empty: object) -> object:
        """Parse a stored YAML file, `empty` for blank content. Raises StorageNotFoundError when absent."""
        raw, _ = read_text(self._store, f"{MODEL}/{filename}")
        try:
            return yaml.safe_load(raw) or empty
        except yaml.YAMLError as exc:
            raise ValueError(f"{filename} is not valid YAML") from exc

    def _dump_yaml(self, filename: str, data: object, **options: bool) -> None:
        overwrite_text(self._store, f"{MODEL}/{filename}", yaml.safe_dump(data, sort_keys=False, **options))

    def _load_or_seed(self, filename: str, empty: object, seed: object, **options: bool) -> object:
        """The stored YAML, or *seed* written in its place when the file is missing."""
        try:
            return self._load_yaml(filename, empty)
        except StorageNotFoundError:
            try:
                create_text(self._store, f"{MODEL}/{filename}", yaml.safe_dump(seed, sort_keys=False, **options))
            except FileExistsError:
                # Another host's file arrived meanwhile (`lib.machine_sync.settings_sync`)
                return self._load_yaml(filename, empty)
            return seed

    def load(self) -> dict[str, dict[str, Any]]:
        """Return the catalog, seeding `DEFAULT_PROVIDERS` when none is stored and migrating legacy keys and gateway rows once."""
        stored = self._load_or_seed(MODEL_PROVIDERS_FILE, {}, DEFAULT_PROVIDERS, allow_unicode=True)
        renamed = _renamed_provider_ids(stored)
        providers = _validate(stored if renamed is None else renamed)
        migrated = _migrated_providers(providers)
        if migrated is not None:
            return self.save(migrated)
        return providers if renamed is None else self.save(providers)

    def save(self, providers: object) -> dict[str, dict[str, Any]]:
        cleaned = _validate(providers)
        self._dump_yaml(MODEL_PROVIDERS_FILE, cleaned, allow_unicode=True)
        return cleaned

    def load_defaults(self) -> dict[str, str]:
        """Return the current defaults, the shipped one where none usable is stored; rewrites the file only to drop legacy keys."""
        stored = self._load_or_seed(MODEL_DEFAULTS_FILE, {}, dict(DEFAULT_MODEL_DEFAULTS))
        migrated = _migrated_defaults(stored)
        if migrated is None:
            return _current_defaults(stored)
        self._dump_yaml(MODEL_DEFAULTS_FILE, migrated)
        return _current_defaults(migrated)

    def save_defaults(self, defaults: object) -> dict[str, str]:
        cleaned = _checked_defaults(defaults)
        self._dump_yaml(MODEL_DEFAULTS_FILE, cleaned)
        return cleaned

    def load_tab_order(self) -> list[str]:
        """Persisted selector-tab order, e.g. `["Ollama", "Pi", "OpenAI"]`, a legacy `OMP` entry renamed once.

        Entries no longer present in the catalog are harmless leftovers; the
        caller ranks known tabs by position here and appends any unlisted
        tab alphabetically, so a stale or empty order never hides a tab.
        """
        try:
            order = self._load_yaml(MODEL_TAB_ORDER_FILE, [])
        except StorageNotFoundError:
            return []
        labels = _labels(order, "model-tab-order.yaml must be a list of non-empty tab labels")
        if LEGACY_LABEL not in labels or pi_models.PROVIDER_LABEL in labels:
            return labels
        return self.save_tab_order([pi_models.PROVIDER_LABEL if label == LEGACY_LABEL else label for label in labels])

    def save_tab_order(self, order: object) -> list[str]:
        cleaned = _labels(order, "Tab order must be a list of non-empty labels")
        self._dump_yaml(MODEL_TAB_ORDER_FILE, cleaned, allow_unicode=True)
        return cleaned
