"""The Pi model source: catalog from genai-host's gateway and effort ladders."""

import json
from pathlib import Path
import ssl

import httpx
import pytest

from lib.model_access import pi_models

CASES_FILE = Path(__file__).resolve().parents[4] / "src/frontend/lib/__tests__/piModelCases.json"
CASES = json.loads(CASES_FILE.read_text(encoding="utf-8"))

ENTRIES = [
    {
        "id": "anthropic/claude-opus-4-5",
        "object": "model",
        "owned_by": "anthropic",
        "name": "Claude Opus 4.5",
        "context_window": 200000,
        "max_tokens": 64000,
        "input": ["text", "image"],
        "reasoning": True,
        "thinking_levels": ["off", "minimal", "low", "medium", "high"],
    },
    {"id": "anthropic/claude-3-haiku", "owned_by": "anthropic", "name": "Claude Haiku 3", "input": ["text"], "thinking_levels": []},
    {"id": "openrouter/vendor/model", "owned_by": "openrouter"},
    {"id": "", "owned_by": "anthropic"},
]


@pytest.fixture(autouse=True)
def _isolated_genai_host(monkeypatch, tmp_path):
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(tmp_path / "genai-host.token"))
    monkeypatch.setenv("GIGACHAD_GENAI_HOST_URL", "http://127.0.0.1:8399")
    pi_models.reset_cache()
    yield
    pi_models.reset_cache()


def _start_genai_host(tmp_path, token: str = "host-token") -> None:
    (tmp_path / "genai-host.token").write_text(f"{token}\n", encoding="utf-8")


def _serve(monkeypatch, handler) -> list[httpx.Request]:
    """Answer the gateway's HTTP calls with *handler*, recording each request."""
    requests: list[httpx.Request] = []
    transport = httpx.MockTransport(lambda request: requests.append(request) or handler(request))
    def get(url: str, verify: ssl.SSLContext, **kwargs) -> httpx.Response:
        return httpx.Client(transport=transport, verify=verify).get(url, **kwargs)

    monkeypatch.setattr(pi_models.httpx, "get", get)
    return requests


@pytest.mark.parametrize("case", CASES["gatewayIds"], ids=[case["selector"] for case in CASES["gatewayIds"]])
def test_a_stored_selector_has_the_gateway_id_of_the_shared_case(case):
    assert pi_models.gateway_model_id(case["selector"]) == case["gatewayId"]


def test_pi_picks_are_sourced_as_the_shared_case_says():
    assert CASES["source"] == pi_models.SOURCE


def test_catalog_groups_gateway_models_by_provider(tmp_path, monkeypatch):
    _start_genai_host(tmp_path)
    requests = _serve(monkeypatch, lambda _request: httpx.Response(200, json={"object": "list", "data": ENTRIES}))

    catalog = pi_models.catalog()

    assert str(requests[0].url) == "http://127.0.0.1:8399/v1/models"
    assert requests[0].headers["Authorization"] == "Bearer host-token"
    assert (catalog["installed"], catalog["online"], catalog["provider_id"]) == (True, True, "litellm_proxy")
    anthropic, openrouter = catalog["providers"]
    assert (anthropic["label"], openrouter["label"]) == ("Anthropic", "OpenRouter")
    # Sorted by id, blank ids dropped, vision from the input modalities, a bare row still has a usable name.
    assert [model["id"] for model in anthropic["models"]] == ["anthropic/claude-3-haiku", "anthropic/claude-opus-4-5"]
    assert [model["vision"] for model in anthropic["models"]] == [False, True]
    assert anthropic["models"][1]["context_window"] == 200000
    # Pi's thinking ladder per model, empty for a model that cannot reason or a row without one.
    assert [model["thinking_levels"] for model in anthropic["models"]] == [[], ["off", "minimal", "low", "medium", "high"]]
    assert openrouter["models"][0]["thinking_levels"] == []
    assert openrouter["models"][0]["name"] == "openrouter/vendor/model"


def test_catalog_reports_an_offline_gateway_instead_of_raising(tmp_path, monkeypatch):
    _start_genai_host(tmp_path)

    def refuse(_request):
        raise httpx.ConnectError("connection refused")

    _serve(monkeypatch, refuse)
    catalog = pi_models.catalog()

    assert (catalog["installed"], catalog["online"]) == (True, False)
    assert "connection refused" in catalog["error"]


def test_thinking_levels_are_pis_ladder_and_unknown_reads_as_none(tmp_path, monkeypatch):
    _start_genai_host(tmp_path)
    _serve(monkeypatch, lambda _request: httpx.Response(200, json={"data": ENTRIES}))

    assert pi_models.thinking_levels("anthropic/claude-opus-4-5") == ["off", "minimal", "low", "medium", "high"]
    assert pi_models.thinking_levels("anthropic/claude-3-haiku") == []
    assert pi_models.thinking_levels("anthropic/unlisted") is None


def test_a_model_list_that_could_not_be_read_hides_no_image_and_is_read_again(tmp_path, monkeypatch):
    _start_genai_host(tmp_path)
    answers = [httpx.Response(503), httpx.Response(200, json={"object": "list", "data": ENTRIES})]
    requests = _serve(monkeypatch, lambda _request: answers.pop(0))

    assert pi_models.sees_images("anthropic/claude-opus-4-5")

    assert pi_models.sees_images("litellm_proxy/anthropic/claude-opus-4-5")
    assert not pi_models.sees_images("anthropic/claude-3-haiku")
    assert not pi_models.sees_images("anthropic/not-served")
    assert len(requests) == 2
