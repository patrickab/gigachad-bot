"""Mounted git repositories reach the factory's list, and nothing that fails there reaches the caller."""

import asyncio

import pytest

from lib.factory_client import mounted_repositories
from lib.factory_client.factory_cli import FactoryCallError, FactoryPluginMissing
from tests.support.git import git


@pytest.fixture(name="calls")
def calls_fixture(monkeypatch, tmp_path):
    calls = []

    async def factory_call(action, params):
        calls.append((action, params))
        return {"repos": [str(tmp_path / "known")]}

    async def factory_actions():
        return {"config.form": {}}

    monkeypatch.setattr(mounted_repositories, "factory_call", factory_call)
    monkeypatch.setattr(mounted_repositories, "factory_actions", factory_actions)
    monkeypatch.setattr(mounted_repositories, "is_preview", lambda: False)
    return calls


def _repository(folder):
    folder.mkdir()
    git(folder, "init", "-q")
    return folder


def test_only_unknown_git_repositories_are_registered(calls, tmp_path):
    known, new = _repository(tmp_path / "known"), _repository(tmp_path / "new")
    (new / "sub").mkdir()
    (tmp_path / "plain").mkdir()

    folders = [known, new, new / "sub", tmp_path / "plain", tmp_path / "gone"]
    asyncio.run(mounted_repositories.register(str(folder) for folder in folders))

    assert calls == [("repos.list", {}), ("repos.add", {"repo": str(new)})]


def test_a_factory_that_does_not_answer_is_no_error_and_asked_again(calls, tmp_path, monkeypatch):
    async def fail(*_args):
        raise FactoryPluginMissing("no factory")

    monkeypatch.setattr(mounted_repositories, "factory_call", fail)
    assert asyncio.run(mounted_repositories.register([str(_repository(tmp_path / "new"))])) is False


def test_a_preview_registers_nothing(calls, tmp_path, monkeypatch):
    monkeypatch.setattr(mounted_repositories, "is_preview", lambda: True)
    asyncio.run(mounted_repositories.register([str(_repository(tmp_path / "new"))]))
    assert calls == []


def test_a_release_without_the_setup_form_gets_no_repository_yet(calls, tmp_path, monkeypatch):
    async def older_actions():
        return {"repos.add": {}}

    monkeypatch.setattr(mounted_repositories, "factory_actions", older_actions)
    assert asyncio.run(mounted_repositories.register([str(_repository(tmp_path / "new"))])) is False
    assert calls == [("repos.list", {})]


def test_one_refused_repository_does_not_hold_back_the_others(calls, tmp_path, monkeypatch):
    added = []

    async def factory_call(action, params):
        if action == "repos.list":
            return {"repos": []}
        if params["repo"].endswith("first"):
            raise FactoryCallError("failed", "no")
        added.append(params["repo"])
        return None

    monkeypatch.setattr(mounted_repositories, "factory_call", factory_call)
    folders = [str(_repository(tmp_path / name)) for name in ("first", "second")]
    assert asyncio.run(mounted_repositories.register(folders)) is True
    assert added == [folders[1]]


def test_a_submodule_is_not_registered(calls, tmp_path):
    source, outer = _repository(tmp_path / "source"), _repository(tmp_path / "outer")
    git(source, "commit", "-q", "--allow-empty", "-m", "start")
    git(outer, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(source), "inner")
    asyncio.run(mounted_repositories.register([str(outer / "inner")]))
    assert calls == []
