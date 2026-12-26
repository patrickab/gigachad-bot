"""A login without host access can always chat: the real app and database, with only the model gateway faked.

Each request is one the page of such a login makes. The gateway fake answers for `SERVED` and refuses every other model, as
genai-host does.
"""

from collections.abc import AsyncIterator
from typing import Any

from fastapi.testclient import TestClient
import pytest

from backend.server import app
from lib.model_access import completions, ollama_models, pi_models
from lib.storage import postgres_pool as postgres_pool_module
from tests.support.database import (  # noqa: F401
    clean_database_fixture,
    database_url_fixture,
    postgres_pool_fixture,
)
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

SERVED = "anthropic/model-served"
SERVED_SELECTOR = f"litellm_proxy/{SERVED}"
# A model the login's stored catalogue still lists, but the gateway no longer offers.
RETIRED_SELECTOR = "litellm_proxy/anthropic/model-retired"
GUEST = {"Tailscale-User-Login": "guest@example.test", "Origin": "http://localhost:2999"}


@pytest.fixture
def guest(monkeypatch, postgres_pool, clean_database) -> TestClient:
    async def answer(model: str, *_: Any, **__: Any) -> AsyncIterator[str]:
        if model != SERVED_SELECTOR:
            raise completions.ModelNotServed(f"Model {model or '<none>'} is not served by the gateway.")
        yield "Hello"

    monkeypatch.setenv("GIGACHAD_ALLOWED_LOGINS", GUEST["Tailscale-User-Login"])
    monkeypatch.setattr(postgres_pool_module, "_postgres_pool", postgres_pool)
    monkeypatch.setattr(completions, "stream_text", answer)
    monkeypatch.setattr(pi_models, "served_ladders", lambda: {SERVED: []})
    monkeypatch.setattr(ollama_models, "sync_pi_provider", list)
    # Without the lifespan: chatting needs none of its background work.
    return TestClient(app, base_url="http://localhost", headers=GUEST)


def _reply(guest: TestClient, model: str) -> str:
    response = guest.post("/api/chat", json={"model": model, "chat_id": "c1", "user_msg": "hi"})
    assert response.status_code == 200, response.text
    return response.text.replace("\r\n", "\n")


def test_a_login_without_host_access_opens_the_app_chats_and_keeps_the_chat(guest):
    opened = {path: guest.get(path) for path in ("/api/config", "/api/settings", "/api/prompts", "/api/models",
                                                "/api/projects", "/api/chat-histories/all")}
    assert {path: answer.status_code for path, answer in opened.items()} == dict.fromkeys(opened, 200)
    assert opened["/api/config"].json()["host_access"] is False

    assert "event: token\ndata: Hello" in _reply(guest, SERVED_SELECTOR)

    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello"}]
    saved = guest.put("/api/chat-histories/first.json", json={"messages": messages, "chat_id": "c1"})
    assert saved.status_code == 200, saved.text
    assert guest.get("/api/chat-histories/first.json").json()["messages"] == messages


@pytest.mark.xfail(strict=True, reason="bug: a browser without a remembered model sends none, and the turn fails")
def test_a_turn_without_a_chosen_model_is_answered(guest):
    assert "event: token" in _reply(guest, "")


@pytest.mark.xfail(strict=True, reason="bug: a model the gateway dropped stays selectable, and the turn fails")
def test_a_turn_with_a_model_that_is_no_longer_served_is_answered(guest):
    assert "event: token" in _reply(guest, RETIRED_SELECTOR)
