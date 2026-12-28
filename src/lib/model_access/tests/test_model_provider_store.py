"""`ModelProviderStore`: the stored catalog, model defaults and tab order, legacy files included."""

import pytest
import yaml

from lib.model_access.model_provider_store import (
    DEFAULT_MODEL_DEFAULTS,
    FACTORY_CONFIG,
    MODEL_DEFAULTS_FILE,
    MODEL_PROVIDERS_FILE,
    MODEL_TAB_ORDER_FILE,
    OPENAI_PROVIDER,
    ModelProviderStore,
    providers_for_ui,
)
from lib.storage.data_store import StorageError
from lib.storage.storage_namespace import MODEL
from tests.support.database import clean_database_fixture, data_store_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401


def test_provider_catalog_round_trips_yaml_and_rejects_duplicates(data_store):
    catalog = ModelProviderStore(data_store)
    providers = {"Together": {"provider_id": "together_ai", "models": ["meta-llama/Llama-3.3-70B"]}}

    assert catalog.save(providers) == providers
    assert catalog.load() == providers
    content, _ = data_store.read_bytes(f"{MODEL}/{MODEL_PROVIDERS_FILE}")
    assert "Together:" in content.decode()

    try:
        catalog.save({"Together": {"provider_id": "together_ai", "models": ["a", "a"]}})
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate model names must be rejected")


def test_provider_catalog_propagates_primary_store_errors():
    class UnavailableStore:
        def read_bytes(self, key):
            raise StorageError("offline")

        def write_bytes(self, key, content, *, expected=None):
            raise StorageError("offline")

    catalog = ModelProviderStore(UnavailableStore())

    with pytest.raises(StorageError, match="offline"):
        catalog.load()


def test_openai_provider_is_visible_only_with_an_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "OpenAI" not in providers_for_ui({})

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert providers_for_ui({})["OpenAI"] == OPENAI_PROVIDER


@pytest.mark.parametrize(
    "stored",
    [
        b"small_model: mine/small\n",
        b"small_model: mine/small\nvision_model: ' '\n",
        b"small_model: mine/small\nlater_model: mine/later\n",
    ],
    ids=["missing", "unusable", "unknown"],
)
def test_a_defaults_file_of_another_shape_keeps_the_other_choices_and_is_not_rewritten(data_store, stored):
    data_store.write_bytes(f"{MODEL}/{MODEL_DEFAULTS_FILE}", stored)

    defaults = ModelProviderStore(data_store).load_defaults()

    assert defaults == {**DEFAULT_MODEL_DEFAULTS, "small_model": "mine/small"}
    content, _ = data_store.read_bytes(f"{MODEL}/{MODEL_DEFAULTS_FILE}")
    assert content == stored


def test_legacy_default_keys_are_dropped_once_and_the_other_defaults_survive(data_store):
    """The chat, sandbox (also as pre-Pi `omp_model`) and memory defaults go; every other key stays in the file."""
    stored = {
        "default_model": "a/chat",
        "small_model": "a/small",
        "memory_model": "a/memory",
        "vision_model": "a/vision",
        "sandbox_model": "a/sandbox",
        "omp_model": "a/omp",
        "later_model": "a/later",
    }
    data_store.write_bytes(f"{MODEL}/{MODEL_DEFAULTS_FILE}", yaml.safe_dump(stored, sort_keys=False).encode())
    catalog = ModelProviderStore(data_store)

    defaults = catalog.load_defaults()

    assert defaults == {"small_model": "a/small", "vision_model": "a/vision"}
    assert list(defaults) == ["small_model", "vision_model"]
    content, _ = data_store.read_bytes(f"{MODEL}/{MODEL_DEFAULTS_FILE}")
    assert yaml.safe_load(content) == {**defaults, "later_model": "a/later"}
    assert catalog.load_defaults() == defaults


def test_legacy_gateway_rows_migrate_once_into_the_pi_row(data_store):
    """Pre-Pi `omp` rows, per login or already folded, become one `Pi` row; stored selectors keep their spelling."""
    catalog = ModelProviderStore(data_store)
    catalog.save({
        "OMP · Anthropic": {"provider_id": "litellm_proxy", "models": ["anthropic/claude-opus-5"], "source": "omp"},
        "Gemini": {"provider_id": "gemini", "models": ["gemini-3.1-pro"]},
        "OMP · OpenAI Codex": {
            "provider_id": "litellm_proxy",
            "models": ["openai-codex/gpt-5.2", "anthropic/claude-opus-5"],
            "source": "omp",
        },
    })

    providers = catalog.load()

    # Merged in row order at the first legacy row's position, deduped, the other provider untouched.
    assert list(providers) == ["Pi", "Gemini"]
    assert providers["Pi"] == {
        "provider_id": "litellm_proxy",
        "models": ["anthropic/claude-opus-5", "openai-codex/gpt-5.2"],
        "source": "pi",
    }
    content, _ = data_store.read_bytes(f"{MODEL}/{MODEL_PROVIDERS_FILE}")
    assert "omp" not in content.decode()
    assert catalog.load() == providers


def test_legacy_litellm_id_key_migrates_once_and_keeps_its_value(data_store):
    """A pre-Pi `litellm_id` prefix is stored as `provider_id`, the `litellm_proxy` value and row order unchanged."""
    legacy = {
        "Pi": {"litellm_id": "litellm_proxy", "models": ["anthropic/claude-opus-5"], "source": "pi"},
        "Gemini": {"litellm_id": "gemini", "models": ["gemini-3.1-pro"]},
    }
    data_store.write_bytes(f"{MODEL}/{MODEL_PROVIDERS_FILE}", yaml.safe_dump(legacy, sort_keys=False).encode())
    catalog = ModelProviderStore(data_store)

    providers = catalog.load()

    assert providers == {
        "Pi": {"provider_id": "litellm_proxy", "models": ["anthropic/claude-opus-5"], "source": "pi"},
        "Gemini": {"provider_id": "gemini", "models": ["gemini-3.1-pro"]},
    }
    content, _ = data_store.read_bytes(f"{MODEL}/{MODEL_PROVIDERS_FILE}")
    assert "litellm_id" not in content.decode()
    assert catalog.load() == providers


def test_legacy_tab_order_entry_is_renamed_once(data_store):
    data_store.write_bytes(f"{MODEL}/{MODEL_TAB_ORDER_FILE}", b"- OMP\n- OpenAI\n")
    catalog = ModelProviderStore(data_store)

    assert catalog.load_tab_order() == ["Pi", "OpenAI"]
    content, _ = data_store.read_bytes(f"{MODEL}/{MODEL_TAB_ORDER_FILE}")
    assert content.decode() == "- Pi\n- OpenAI\n"


def test_a_preview_offers_the_factorys_models_beside_the_stored_ones(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    stored = {"Pi": {"provider_id": "litellm_proxy", "models": ["mine/own"], "source": "pi"}}
    assert providers_for_ui(stored) == stored

    tiers = yaml.safe_load(FACTORY_CONFIG.read_text())["settings"]["models"]
    monkeypatch.setenv("GIGACHAD_PREVIEW_MODEL", tiers["cheap"])
    offered = list(dict.fromkeys(tiers.values()))
    assert providers_for_ui({}) == {"Pi": {**stored["Pi"], "models": offered}}
    assert providers_for_ui(stored)["Pi"]["models"] == ["mine/own", *offered]
    assert stored["Pi"]["models"] == ["mine/own"]
