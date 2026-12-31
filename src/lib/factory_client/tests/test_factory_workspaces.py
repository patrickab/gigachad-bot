"""When the factory is asked again for a repository's targets, seen on a real repository."""

import asyncio
from pathlib import Path
from urllib.parse import quote

import pytest

from lib.factory_client import factory_changes, factory_cli, factory_workspaces
from lib.factory_client.factory_cli import FactoryCallError
from tests.support.git import git


def _registration(repo: Path) -> Path:
    return factory_changes.factory_home() / "repos" / f"{quote(str(repo), safe='')}.yaml"


@pytest.fixture
def repo(tmp_path) -> Path:
    """A registered repository on `main`, with a `feature` branch, a `work` branch in a slot worktree and an origin."""
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    git(repo, "commit", "-q", "--allow-empty", "-m", "first")
    git(repo, "branch", "feature")
    git(repo, "worktree", "add", "-q", "-b", "work", str(tmp_path / "slot-1"))
    git(repo, "update-ref", "refs/remotes/origin/main", "main")
    git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
    _registration(repo).parent.mkdir(parents=True, exist_ok=True)
    _registration(repo).touch()
    return repo


class FakeFactory:
    def __init__(self) -> None:
        self.calls = 0
        self.refusals: list[FactoryCallError] = []

    async def call(self, _action, _params) -> dict:
        self.calls += 1
        if self.refusals:
            raise self.refusals.pop()
        return {"current": "main", "branches": ["main"], "noWorktree": None}


@pytest.fixture
def factory(monkeypatch) -> FakeFactory:
    factory = FakeFactory()
    monkeypatch.setattr(factory_cli, "factory_call", factory.call)
    return factory


def _fetch_origin(repo: Path) -> None:
    fetched = git(repo, "commit-tree", "-m", "fetched", "-p", "main", "main^{tree}")
    git(repo, "update-ref", "refs/remotes/origin/main", fetched)


CHANGES = {
    "nothing": (lambda repo: None, False),
    "commit on a slot branch": (lambda repo: git(repo.parent / "slot-1", "commit", "--allow-empty", "-m", "more"), False),
    "new branch in a slot": (lambda repo: git(repo, "worktree", "add", "-b", "new", str(repo.parent / "slot-2")), False),
    "fetch moves origin's tip": (_fetch_origin, False),
    "commit on a listed branch": (lambda repo: git(repo, "commit", "--allow-empty", "-m", "more"), True),
    "branch created": (lambda repo: git(repo, "branch", "new"), True),
    "branch deleted": (lambda repo: git(repo, "branch", "-D", "feature"), True),
    "slot worktree gone": (lambda repo: git(repo, "worktree", "remove", str(repo.parent / "slot-1")), True),
    "another branch checked out": (lambda repo: git(repo, "checkout", "feature"), True),
    "origin/HEAD renamed": (
        lambda repo: git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/missing"), True,
    ),
    "registration removed": (lambda repo: _registration(repo).unlink(), True),
}


@pytest.mark.parametrize(("change", "is_asked_again"), CHANGES.values(), ids=CHANGES.keys())
def test_the_factory_is_asked_again_only_when_the_targets_sources_changed(repo, factory, change, is_asked_again):
    asyncio.run(factory_workspaces.list_targets(repo))
    change(repo)
    asyncio.run(factory_workspaces.list_targets(repo))

    assert factory.calls == (2 if is_asked_again else 1)


def test_all_folders_of_a_repository_share_one_answer(repo, factory):
    first = asyncio.run(factory_workspaces.list_targets(repo))

    assert asyncio.run(factory_workspaces.list_targets(repo / "sub")) is first
    assert factory.calls == 1


def test_the_factory_is_asked_when_the_sources_cannot_be_read(repo, factory):
    # `for-each-ref` prints a worktree path with a newline over two lines.
    git(repo, "worktree", "add", "-q", "-b", "split", str(repo.parent / "two\nlines"))

    assert asyncio.run(factory_workspaces.list_targets(repo)).current == "main"


def test_a_refused_call_is_not_remembered(repo, factory):
    factory.refusals.append(FactoryCallError("error", "broken"))

    with pytest.raises(FactoryCallError):
        asyncio.run(factory_workspaces.list_targets(repo))

    assert asyncio.run(factory_workspaces.list_targets(repo)).current == "main"
