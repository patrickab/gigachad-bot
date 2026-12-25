from fastapi import HTTPException
import pytest

from backend.routes.models import PromptSave, save_prompt
from lib.prompt_store import PromptStore, seed_prompts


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


def test_a_new_prompt_under_a_taken_slug_is_refused_while_a_save_overwrites(data_store):
    prompts = PromptStore(data_store)
    save_prompt("tutor", PromptSave(content="Teach", create=True), prompts)

    with pytest.raises(HTTPException) as refusal:
        save_prompt("tutor", PromptSave(content="", create=True), prompts)
    assert refusal.value.status_code == 409
    assert prompts.get_raw("tutor") == "Teach"

    save_prompt("tutor", PromptSave(content="Teach well"), prompts)
    assert prompts.get_raw("tutor") == "Teach well"
