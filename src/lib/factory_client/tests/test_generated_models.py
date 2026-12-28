"""The models generated from the factory's answer schemas, read and written through `AnswerModel`."""

import pytest

from lib.factory_client.generated_models import WorkspaceTargets

ANSWER = {"current": "main", "branches": ["main"], "noWorktree": "off"}


@pytest.mark.parametrize("name", ["noWorktree", "no_worktree"])
def test_an_answer_is_read_by_the_sources_names_and_by_its_own(name) -> None:
    targets = WorkspaceTargets.model_validate({"current": None, "branches": [], name: "off"})

    assert targets.no_worktree == "off"


def test_unknown_fields_are_ignored() -> None:
    assert WorkspaceTargets.model_validate(ANSWER | {"added": 1}) == WorkspaceTargets.model_validate(ANSWER)


def test_a_missing_optional_field_is_none() -> None:
    assert WorkspaceTargets.model_validate({"current": None, "branches": []}).no_worktree is None


@pytest.mark.parametrize("by_alias", [None, True], ids=["as Python writes", "as FastAPI writes"])
def test_an_answer_is_written_in_snake_case(by_alias) -> None:
    written = WorkspaceTargets.model_validate(ANSWER).model_dump(by_alias=by_alias)

    assert written == {"current": "main", "branches": ["main"], "no_worktree": "off"}
