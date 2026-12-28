"""Tests what the model provider store saves and loads, and which providers it offers."""

import pytest
import yaml

from lib.model_access.model_provider_store import (
    DEFAULT_MODEL_DEFAULTS,
    FACTORY_CONFIG,
    MODEL_DEFAULTS_FILE,
    MODEL_PROVIDERS_FILE,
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


def test_a_saved_tab_order_is_loaded_again(data_store):
    catalog = ModelProviderStore(data_store)
    catalog.save_tab_order(["Pi", "OpenAI"])

    assert catalog.load_tab_order() == ["Pi", "OpenAI"]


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
