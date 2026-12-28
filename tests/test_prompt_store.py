"""The prompt library: seeding the shipped prompts, saving edited ones, and the tools the Tutor prompt names."""

import json
import re

from fastapi import HTTPException
import pytest

from backend.routes.models import PromptSave, save_prompt
import config
from lib.model_access.prompt_store import PromptStore, seed_prompts
from tests.shell import REPOSITORY
from tests.support.database import clean_database_fixture, data_store_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401


def test_prompt_seed_preserves_edits_and_deletions(data_store):
    seed_prompts(data_store)
    prompt_key = next(
        entry.key for entry in data_store.list("prompt", recursive=True) if entry.key.endswith(".md")
    )

    _, revision = data_store.read_bytes(prompt_key)
    data_store.write_bytes(prompt_key, b"User edit", expected=revision)
    seed_prompts(data_store)
    assert data_store.read_bytes(prompt_key)[0] == b"User edit"

    data_store.delete(prompt_key)
    seed_prompts(data_store)
    assert not data_store.exists(prompt_key)


def test_prompts_are_seeded_in_one_step(data_store, monkeypatch):
    def refuse(*_, **__):
        raise AssertionError("a look in between takes the missing prompts for deleted ones")

    monkeypatch.setattr(data_store, "write_bytes", refuse)
    seed_prompts(data_store)

    assert PromptStore(data_store).get_raw("tutor")


def test_seeding_leaves_prompts_that_arrived_meanwhile(data_store, monkeypatch):
    data_store.write_bytes("prompt/tutor.md", b"from another host")
    monkeypatch.setattr(data_store, "exists", lambda _: False)

    seed_prompts(data_store)

    assert data_store.read_bytes("prompt/tutor.md")[0] == b"from another host"


def test_a_new_prompt_under_a_taken_slug_is_refused_while_a_save_overwrites(data_store):
    prompts = PromptStore(data_store)
    save_prompt("tutor", PromptSave(content="Teach", create=True), prompts)

    with pytest.raises(HTTPException) as refusal:
        save_prompt("tutor", PromptSave(content="", create=True), prompts)
    assert refusal.value.status_code == 409
    assert prompts.get_raw("tutor") == "Teach"

    save_prompt("tutor", PromptSave(content="Teach well"), prompts)
    assert prompts.get_raw("tutor") == "Teach well"


CODE_BLOCKS_DRAWN_AS_PICTURES = {"mermaid", "markmap"}


def _chat_tools() -> set[str]:
    source = (REPOSITORY / "genai-host/src/tools/chatTools.ts").read_text(encoding="utf-8")
    [names] = re.findall(r"^export const CHAT_TOOLS = (\[.*?\]);$", source, re.MULTILINE)
    return set(json.loads(names))


def test_the_tutor_prompt_names_only_tools_the_chat_offers():
    tutor_prompt = (config.TEMPLATES / "prompts" / "tutor.md").read_text(encoding="utf-8")
    # The prompt writes tool names, and no other plain word, in backticks.
    named_tools = set(re.findall(r"`(\w+)`", tutor_prompt))

    assert named_tools, "the Tutor prompt names no tool"
    assert named_tools <= _chat_tools() | CODE_BLOCKS_DRAWN_AS_PICTURES
