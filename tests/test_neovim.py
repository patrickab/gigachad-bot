import asyncio
import contextlib
import itertools
import json
import os
from pathlib import Path
import shutil

import pytest
from starlette.websockets import WebSocketDisconnect, WebSocketState

from backend import websocket_origin
from backend.identity import get_request_identity
from backend.routes import neovim as neovim_route
from backend.routes.deps import get_file_roots
from lib.host_programs import neovim_session
from lib.host_programs.neovim_rpc import NeovimRpcError
from lib.host_programs.neovim_session import ClipboardError, NeovimSession
from tests.support.file_roots import mounted_roots
from tests.support.routes import request_identity, route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

requires_nvim = pytest.mark.skipif(shutil.which("nvim") is None, reason="nvim is not installed")


@pytest.fixture
def neovim_home(tmp_path, monkeypatch):
    """Empty Neovim config and state, so tests never load the developer's setup."""
    for variable in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(variable, str(tmp_path / variable.lower()))
    config_dir = tmp_path / "xdg_config_home" / "nvim"
    config_dir.mkdir(parents=True)
    return config_dir


@pytest.mark.parametrize(
    ("cors_origins", "origin", "trusted"),
    [
        (["*"], "http://localhost:2999", True),
        (["*"], "http://127.0.0.1:2999", True),
        (["*"], "https://evil.example", False),
        (["*"], None, False),
        (["https://gigachad-bot.vercel.app"], "https://gigachad-bot.vercel.app", True),
        (["https://gigachad-bot.vercel.app"], "http://localhost:2999", False),
    ],
)
def test_terminal_origin_policy(monkeypatch, cors_origins, origin, trusted):
    monkeypatch.setattr(websocket_origin, "CORS_ORIGINS", cors_origins)
    assert websocket_origin.is_trusted_origin(origin) is trusted


@pytest.mark.parametrize(
    ("has_host_access", "origin"),
    [(False, "http://localhost:2999"), (True, "https://evil.example")],
)
def test_session_refuses_untrusted_requests(monkeypatch, neovim_home, has_host_access, origin):
    monkeypatch.setattr(websocket_origin, "CORS_ORIGINS", ["*"])
    client = route_client(
        neovim_route.router, overrides={get_request_identity: request_identity(has_host_access), get_file_roots: None}
    )
    with (
        pytest.raises(WebSocketDisconnect) as refused,
        client.websocket_connect("/api/neovim/session", headers={"origin": origin}),
    ):
        pass
    assert refused.value.code == 1008


@requires_nvim
async def test_write_persists_through_save_and_failed_save_keeps_buffer_modified(neovim_home):
    saved: asyncio.Queue[str] = asyncio.Queue()
    rejections = iter([False, True, False])

    async def save(path: str, text: str, base: str) -> str:
        await saved.put(text)
        if next(rejections):
            raise RuntimeError("stale revision")
        return text.replace("line", "LINE")

    session = NeovimSession.spawn("notes.md", "# Title\nbody", rows=24, cols=80, cwd=neovim_home)
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, lambda text: None), 15)

        session.write_input(b"Goline\x1b:w\r")
        assert await asyncio.wait_for(saved.get(), 10) == "# Title\nbody\nline\n"

        # Over RPC, as Neovim holds the screen for 2 s after each error of a typed command
        session.write_input(b"Goextra\x1b")
        await _evaluates_to(session, "[getline('$'), mode()]", ["extra", "n"])
        with pytest.raises(NeovimRpcError, match="stale revision"):
            await asyncio.wait_for(session._rpc.request("nvim_command", "w"), 10)
        assert await asyncio.wait_for(saved.get(), 10) == "# Title\nbody\nLINE\nextra\n"
        with pytest.raises(NeovimRpcError, match="E37"):
            await asyncio.wait_for(session._rpc.request("nvim_command", "q"), 10)
        session.write_input(b":w\r")
        assert await asyncio.wait_for(saved.get(), 10) == "# Title\nbody\nLINE\nextra\n"

        session.write_input(b":q\r")
        assert await asyncio.wait_for(session.wait(), 10) == 0
    finally:
        await session.close()
        await drain


@requires_nvim
async def test_base_content_opens_readonly_left_diff_and_only_working_buffer_saves(neovim_home):
    saved: asyncio.Queue[str] = asyncio.Queue()

    async def save(path: str, text: str, base: str) -> str:
        await saved.put(text)
        return text

    session = NeovimSession.spawn("notes.md", "one\nTWO\n", rows=24, cols=100, cwd=neovim_home, base_content="one\ntwo\n")
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, lambda text: None), 15)
        request = session._rpc.request
        state = await request(
            "nvim_exec_lua",
            """
            local wins = vim.api.nvim_tabpage_list_wins(0)
            table.sort(wins, function(a, b) return vim.fn.win_screenpos(a)[2] < vim.fn.win_screenpos(b)[2] end)
            local function info(w)
              local b = vim.api.nvim_win_get_buf(w)
              return { diff = vim.wo[w].diff, modifiable = vim.bo[b].modifiable, readonly = vim.bo[b].readonly,
                       text = table.concat(vim.api.nvim_buf_get_lines(b, 0, -1, false), "\\n"),
                       current = w == vim.api.nvim_get_current_win() }
            end
            return { #wins, info(wins[1]), info(wins[2]) }
            """,
            [],
        )
        count, left, right = state
        assert count == 2
        assert left == {"diff": True, "modifiable": False, "readonly": True, "text": "one\ntwo", "current": False}
        assert right == {"diff": True, "modifiable": True, "readonly": False, "text": "one\nTWO", "current": True}

        await _typed(session, b"\x17h:w\r")
        assert saved.empty()

        session.write_input(b"\x17lGoedit\x1b:w\r")
        assert await asyncio.wait_for(saved.get(), 10) == "one\nTWO\nedit\n"
    finally:
        await session.close()
        await drain


async def _drain(session: NeovimSession) -> None:
    while await session.read_output() is not None:
        pass


async def _until(condition, seconds: float = 10) -> None:

    async def poll() -> None:
        while not await condition():
            await asyncio.sleep(0.05)

    await asyncio.wait_for(poll(), seconds)


async def _evaluates_to(session: NeovimSession, expression: str, expected: object) -> None:
    async def holds() -> bool:
        return await session._rpc.request("nvim_eval", expression) == expected

    await _until(holds)


_typed_markers = itertools.count(1)


async def _typed(session: NeovimSession, keys: bytes) -> None:
    """Type *keys* and wait until Neovim has carried them out, which leaves an error's hit-enter prompt too."""
    marker = next(_typed_markers)
    session.write_input(keys + f":let g:typed = {marker}\r".encode())
    await _evaluates_to(session, "get(g:, 'typed', 0)", marker)


async def _shows(session: NeovimSession, text: str) -> None:
    """Wait until the last screen line (the message area) contains *text*."""

    async def holds() -> bool:
        line = await session._rpc.request("nvim_eval", "join(map(range(1, &columns), {_, c -> screenstring(&lines, c)}), '')")
        return text in line

    await _until(holds)


@requires_nvim
async def test_yank_and_delete_notify_with_linewise_and_charwise_text(neovim_home):
    yanked: asyncio.Queue[str] = asyncio.Queue()

    async def save(path: str, text: str, base: str) -> str:
        return text

    session = NeovimSession.spawn("notes.md", "alpha beta\ngamma\n", rows=24, cols=80, cwd=neovim_home)
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, yanked.put_nowait), 15)
        session.write_input(b"yw")
        assert await asyncio.wait_for(yanked.get(), 10) == "alpha "
        session.write_input(b"yj")
        assert await asyncio.wait_for(yanked.get(), 10) == "alpha beta\ngamma\n"
        session.write_input(b"dd")  # deletes reach the clipboard like yanks
        assert await asyncio.wait_for(yanked.get(), 10) == "alpha beta\n"
        session.write_input(b"\"_x")  # the black hole register does not
        session.write_input(b"yy")
        assert await asyncio.wait_for(yanked.get(), 10) == "amma\n"
    finally:
        await session.close()
        await drain


@requires_nvim
async def test_escape_in_normal_mode_leaves_after_the_users_own_escape_mapping(neovim_home):
    (neovim_home / "init.lua").write_text(
        'vim.keymap.set("n", "<Esc>", "<Cmd>let g:user_escapes = get(g:, \'user_escapes\', 0) + 1<CR>")\n'
    )
    left: asyncio.Queue[None] = asyncio.Queue()

    async def save(path: str, text: str, base: str) -> str:
        return text

    session = NeovimSession.spawn("notes.md", "alpha\n", rows=24, cols=80, cwd=neovim_home)
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, lambda text: None, on_leave=lambda: left.put_nowait(None)), 15)
        session.write_input(b"ibeta\x1b")  # leaves insert mode only
        await _evaluates_to(session, "mode()", "n")
        assert left.empty()
        session.write_input(b"\x1b")
        await asyncio.wait_for(left.get(), 10)
        await _evaluates_to(session, "get(g:, 'user_escapes', 0)", 1)
    finally:
        await session.close()
        await drain


@requires_nvim
async def test_set_text_applies_hunks_without_moving_the_cursor_and_leaves_the_buffer_unmodified(neovim_home):
    async def save(path: str, text: str, base: str) -> str:
        return text

    session = NeovimSession.spawn(
        "main.tex", "".join(f"line {number}\n" for number in range(1, 21)), rows=24, cols=80, cwd=neovim_home
    )
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, lambda text: None), 15)
        session.write_input(b"10Gl\x1b")
        await _evaluates_to(session, "line('.')", 10)

        await session.set_text("line 1\nline TWO\n" + "".join(f"line {number}\n" for number in range(3, 21)) + "last\n", "main.tex")

        assert await session._rpc.request("nvim_eval", "[line('.'), col('.'), &modified]") == [10, 2, 0]
        text = await session._rpc.request("nvim_eval", "join(getline(1, '$'), '|')")
        assert text.startswith("line 1|line TWO|line 3|") and text.endswith("|line 20|last")
    finally:
        await session.close()
        await drain


@requires_nvim
async def test_set_text_merges_into_a_modified_buffer_which_stays_modified(neovim_home):
    saved: asyncio.Queue[str] = asyncio.Queue()

    async def save(path: str, text: str, base: str) -> str:
        await saved.put(text)
        return text

    session = NeovimSession.spawn("notes.md", "one\ntwo\nthree\nfour\nfive\n", rows=24, cols=80, cwd=neovim_home)
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, lambda text: None), 15)
        session.write_input(b"5GAx\x1b")
        await _evaluates_to(session, "&modified", 1)

        disk = "zero\none\nTWO\nthree\nfour\nfive\n"
        await session.set_text(disk, "notes.md")

        state = await session._rpc.request("nvim_eval", "[join(getline(1, '$'), '|'), line('.'), &modified]")
        # The unrelated remote edits land, the unsaved one stays, the cursor follows its line down.
        assert state == ["zero|one|TWO|three|four|fivex", 6, 1]

        session.write_input(b":w\r")
        assert await asyncio.wait_for(saved.get(), 10) == "zero\none\nTWO\nthree\nfour\nfivex\n"
    finally:
        await session.close()
        await drain


@requires_nvim
@pytest.mark.parametrize("stored", ["one\ntwo\n", "one\ntwo"], ids=["final newline", "no final newline"])
async def test_a_buffer_left_with_the_stored_text_counts_as_saved(neovim_home, stored):
    async def save(path: str, text: str, base: str) -> str:
        return text

    session = NeovimSession.spawn("notes.md", stored, rows=24, cols=80, cwd=neovim_home)
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, lambda text: None), 15)
        session.write_input(b"Gomore\x1b")
        await _evaluates_to(session, "&modified", 1)
        await session.take_edit(stored, "one\ntwo\nmore\n", "notes.md")
        assert await session._rpc.request("nvim_eval", "[getline(1, '$'), &modified]") == [["one", "two"], 0]

        # The file gained the very text that was unsaved
        session.write_input(b"Gomore\x1b")
        await _evaluates_to(session, "&modified", 1)
        await session.set_text("one\ntwo\nmore\n", "notes.md")
        assert await session._rpc.request("nvim_eval", "[getline(1, '$'), &modified]") == [["one", "two", "more"], 0]
    finally:
        await session.close()
        await drain


@requires_nvim
async def test_write_after_the_file_changed_on_disk_saves_the_merged_text(neovim_home, tmp_path):
    saved: asyncio.Queue[str] = asyncio.Queue()

    async def save(path: str, text: str, base: str) -> str:
        await saved.put(text)
        return text

    file = tmp_path / "notes.md"
    file.write_text("a\nb\nc\n")
    session = NeovimSession.spawn("notes.md", "a\nb\nc\n", rows=24, cols=80, cwd=neovim_home, disk_path=file)
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, lambda text: None), 15)
        file.write_text("A\nb\nc\n")

        session.write_input(b"Gox\x1b:w\r")

        assert await asyncio.wait_for(saved.get(), 10) == "A\nb\nc\nx\n"
        # `save` does not suspend, so its reply reached Neovim before this request
        assert await session._rpc.request("nvim_eval", "[join(getline(1, '$'), '|'), &modified]") == ["A|b|c|x", 0]
        await _shows(session, "Saved, merged with the agent's edits")

        file.write_text("A\nb\nc\nx\n")
        session.write_input(b"Goy\x1b:w\r")
        assert await asyncio.wait_for(saved.get(), 10) == "A\nb\nc\nx\ny\n"
        await _shows(session, "Saved notes.md")
    finally:
        await session.close()
        await drain


@requires_nvim
async def test_write_names_the_disk_text_it_merged_with_as_base_also_after_a_refused_write(neovim_home, tmp_path):
    saves: list[tuple[str, str]] = []
    refusals = iter([True, False])

    async def save(path: str, text: str, base: str) -> str:
        saves.append((text, base))
        if next(refusals):
            raise RuntimeError("stale revision")
        return text

    file = tmp_path / "notes.md"
    file.write_text("a\nb\nc\n")
    async with _editing(file, neovim_home, save) as session:
        session.write_input(b"Gox\x1b")
        await _evaluates_to(session, "[getline('$'), mode()]", ["x", "n"])
        file.write_text("A\nb\nc\n")
        with pytest.raises(NeovimRpcError, match="stale revision"):
            await asyncio.wait_for(session._rpc.request("nvim_command", "w"), 10)

        file.write_text("Z\nb\nc\n")
        await asyncio.wait_for(session._rpc.request("nvim_command", "w"), 10)

    assert saves == [("A\nb\nc\nx\n", "A\nb\nc\n"), ("Z\nb\nc\nx\n", "Z\nb\nc\n")]


@requires_nvim
async def test_write_of_a_document_without_a_file_names_the_last_agreed_text_as_base(neovim_home):
    bases: list[str] = []

    async def save(path: str, text: str, base: str) -> str:
        bases.append(base)
        return text

    session = NeovimSession.spawn("notes.md", "a\n", rows=24, cols=80, cwd=neovim_home)
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, lambda text: None), 15)
        await session.set_text("b\n", "notes.md")
        await asyncio.wait_for(session._rpc.request("nvim_command", "w"), 10)
    finally:
        await session.close()
        await drain

    assert bases == ["b\n"]


@requires_nvim
async def test_rename_keeps_the_unsaved_text_and_the_next_write_merges_with_the_renamed_file(neovim_home, tmp_path):
    saved: asyncio.Queue[str] = asyncio.Queue()

    async def save(path: str, text: str, base: str) -> str:
        await saved.put(text)
        return text

    old, new = tmp_path / "notes.md", tmp_path / "ideas.md"
    old.write_text("a\nb\nc\n")
    session = NeovimSession.spawn("notes.md", "a\nb\nc\n", rows=24, cols=80, cwd=neovim_home, disk_path=old)
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, lambda text: None), 15)
        session.write_input(b"Gox\x1b")
        await _evaluates_to(session, "&modified", 1)

        old.rename(new)
        await session.rename("notes.md", "ideas.md", new)

        state = await session._rpc.request("nvim_eval", "[expand('%:t'), join(getline(1, '$'), '|'), &modified]")
        assert state == ["ideas.md", "a|b|c|x", 1]
        new.write_text("A\nb\nc\n")
        session.write_input(b":w\r")
        assert await asyncio.wait_for(saved.get(), 10) == "A\nb\nc\nx\n"
        await _shows(session, "Saved, merged with the agent's edits")

        # Back to the first name: the buffer left under it by the rename must not refuse it
        await session.rename("ideas.md", "notes.md", old)
        assert await session._rpc.request("nvim_eval", "expand('%:t')") == "notes.md"
    finally:
        await session.close()
        await drain


@requires_nvim
async def test_set_text_during_a_write_waits_for_it_and_merges_into_the_stored_text(neovim_home, tmp_path):
    saved: asyncio.Queue[str] = asyncio.Queue()
    answer = asyncio.Event()
    file = tmp_path / "notes.md"

    async def save(path: str, text: str, base: str) -> str:  # the browser's round trip, it stores the text once answered
        await saved.put(text)
        await answer.wait()
        file.write_text(text)
        return text

    file.write_text("a\nb\nc\n")
    session = NeovimSession.spawn("notes.md", "a\nb\nc\n", rows=24, cols=80, cwd=neovim_home, disk_path=file)
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, lambda text: None), 15)
        session.write_input(b"Gox\x1b:w\r")
        assert await asyncio.wait_for(saved.get(), 10) == "a\nb\nc\nx\n"

        # The agent's edit of the old text arrives while the save is pending.
        agent_edit = asyncio.create_task(session.set_text("A\nb\nc\n", "notes.md"))
        await asyncio.sleep(0.2)
        assert not agent_edit.done()
        answer.set()
        await asyncio.wait_for(agent_edit, 10)

        # Both edits are in the buffer, which differs from the stored text and so stays modified.
        assert await session._rpc.request("nvim_eval", "[join(getline(1, '$'), '|'), &modified]") == ["A|b|c|x", 1]

        session.write_input(b":w\r")
        assert await asyncio.wait_for(saved.get(), 10) == "A\nb\nc\nx\n"
        await _evaluates_to(session, "&modified", 0)
        assert file.read_text() == "A\nb\nc\nx\n"
    finally:
        await session.close()
        await drain


@requires_nvim
@pytest.mark.parametrize(
    ("disk", "error"),
    [(b"\xff\xfeA\nb\nc\n", "not UTF-8 text"), (b"A\x00\nb\nc\n", "could not merge with the changed file")],
)
async def test_write_fails_without_writing_when_the_changed_file_cannot_be_merged(neovim_home, tmp_path, disk, error):
    saved: asyncio.Queue[str] = asyncio.Queue()

    async def save(path: str, text: str, base: str) -> str:
        await saved.put(text)
        return text

    file = tmp_path / "notes.md"
    file.write_text("a\nb\nc\n")
    session = NeovimSession.spawn("notes.md", "a\nb\nc\n", rows=24, cols=80, cwd=neovim_home, disk_path=file)
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, lambda text: None), 15)
        file.write_bytes(disk)
        session.write_input(b"Gox\x1b:w\r")

        async def failed() -> bool:
            session.write_input(b"\r")  # dismisses the hit-enter prompt of the error, which holds off requests
            return "Save failed" in await session._rpc.request("nvim_eval", "v:errmsg")

        await _until(failed)
        assert error in await session._rpc.request("nvim_eval", "v:errmsg")
        assert await session._rpc.request("nvim_eval", "[join(getline(1, '$'), '|'), &modified]") == ["a|b|c|x", 1]
        assert saved.empty()
        assert file.read_bytes() == disk
    finally:
        await session.close()
        await drain


@requires_nvim
async def test_the_save_after_a_failed_merge_still_merges_with_the_changed_file(neovim_home, tmp_path, monkeypatch):
    saved: asyncio.Queue[str] = asyncio.Queue()

    async def save(path: str, text: str, base: str) -> str:
        await saved.put(text)
        return text

    file = tmp_path / "notes.md"
    file.write_text("a\nb\nc\n")
    session = NeovimSession.spawn("notes.md", "a\nb\nc\n", rows=24, cols=80, cwd=neovim_home, disk_path=file)
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, lambda text: None), 15)
        file.write_text("A\nb\nc\n")
        session.write_input(b"Gox\x1b")
        await _evaluates_to(session, "[getline('$'), mode()]", ["x", "n"])

        with monkeypatch.context() as without_git:
            without_git.setenv("PATH", str(tmp_path))
            with pytest.raises(NeovimRpcError, match="could not merge with the changed file"):
                await asyncio.wait_for(session._rpc.request("nvim_command", "w"), 10)
        assert saved.empty()
        assert file.read_text() == "A\nb\nc\n"

        await asyncio.wait_for(session._rpc.request("nvim_command", "w"), 10)
        assert saved.get_nowait() == "A\nb\nc\nx\n"
    finally:
        await session.close()
        await drain


def test_only_readable_absolute_documents_have_a_disk_file(tmp_path):
    (tmp_path / "notes.md").write_text("x")
    roots = mounted_roots(tmp_path)

    assert neovim_route.disk_file(roots, str(tmp_path / "notes.md")) == (tmp_path / "notes.md").resolve()
    assert neovim_route.disk_file(roots, str(tmp_path / "missing.md")) is None
    assert neovim_route.disk_file(roots, str(tmp_path.parent / "outside.md")) is None
    assert neovim_route.disk_file(roots, "project/demo/document/notes.md") is None


@requires_nvim
async def test_visual_ask_keymap_reports_the_selected_lines_only_when_requested(neovim_home):
    selections: asyncio.Queue[dict] = asyncio.Queue()

    async def save(path: str, text: str, base: str) -> str:
        return text

    session = NeovimSession.spawn("main.tex", "a\nb\nc\nd\n", rows=24, cols=80, cwd=neovim_home)
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, lambda text: None, selections.put_nowait), 15)
        session.write_input(b"3GVk\\a")
        assert await asyncio.wait_for(selections.get(), 10) == {"path": "main.tex", "start_line": 2, "end_line": 3, "text": "b\nc"}
        assert await session._rpc.request("nvim_eval", "mode()") == "n"
    finally:
        await session.close()
        await drain


def _two_files(tmp_path: Path) -> tuple[Path, Path]:
    first, second = tmp_path / "intro" / "main.tex", tmp_path / "appendix" / "main.tex"
    for file, text in ((first, "intro\n"), (second, "appendix\n")):
        file.parent.mkdir()
        file.write_text(text)
    return first, second


@contextlib.asynccontextmanager
async def _editing(first: Path, home: Path, save, read_clipboard=None):
    """A connected session on the file *first*."""
    session = NeovimSession.spawn(first.name, first.read_text(), rows=24, cols=80, cwd=home, disk_path=first, path=str(first))
    drain = asyncio.create_task(_drain(session))
    try:
        connecting = session.connect(save, lambda text: None, None, None, read_clipboard)
        await asyncio.wait_for(connecting, 15)
        yield session
    finally:
        await session.close()
        await drain


async def _store(path: str, text: str, base: str) -> str:
    return text


async def _buffer_state(session: NeovimSession, path: Path) -> dict:
    return await session._lua("return _G.gigachad_buffer_state(...)", str(path))


@requires_nvim
async def test_each_document_saves_to_its_own_path_and_equal_basenames_do_not_collide(neovim_home, tmp_path):
    saved: asyncio.Queue[tuple[str, str]] = asyncio.Queue()

    async def save(path: str, text: str, base: str) -> str:
        await saved.put((path, text))
        return text

    (neovim_home / "init.lua").write_text("vim.o.hidden = false")  # a config that would refuse to leave a modified buffer
    first, second = _two_files(tmp_path)
    async with _editing(first, neovim_home, save) as session:
        session.write_input(b"Goone\x1b")
        await _evaluates_to(session, "&modified", 1)

        await session.open_file(str(second), second)
        assert await session._rpc.request("nvim_eval", "[getline(1), &modified]") == ["appendix", 0]
        session.write_input(b"Gotwo\x1b:w\r")
        assert await asyncio.wait_for(saved.get(), 10) == (str(second), "appendix\ntwo\n")

        # Switching saved nothing: back on the first document its edit is still unsaved, and `:w` stores it under its own path
        assert saved.empty()
        await session.open_file(str(first), first)
        assert await session._rpc.request("nvim_eval", "[getline(1, '$'), &modified]") == [["intro", "one"], 1]
        session.write_input(b":w\r")
        assert await asyncio.wait_for(saved.get(), 10) == (str(first), "intro\none\n")


@requires_nvim
async def test_set_text_reaches_a_hidden_buffer_and_merges_its_unsaved_edits(neovim_home, tmp_path):
    first, second = _two_files(tmp_path)
    first.write_text("a\nb\nc\n")
    async with _editing(first, neovim_home, _store) as session:
        session.write_input(b"Gox\x1b")
        await _evaluates_to(session, "&modified", 1)
        await session.open_file(str(second), second)

        await session.set_text("A\nb\nc\n", str(first))

        state = await _buffer_state(session, first)
        assert (state["text"], state["modified"]) == ("A\nb\nc\nx\n", True)
        assert await session._rpc.request("nvim_eval", "[getline(1), &modified]") == ["appendix", 0]

        # An unmodified hidden buffer takes the text and stays unmodified, one that is not open is ignored
        await session.open_file(str(first), first)
        await session.set_text("APPENDIX\n", str(second))
        await session.set_text("lost\n", str(tmp_path / "elsewhere.tex"))

        state = await _buffer_state(session, second)
        assert (state["text"], state["modified"]) == ("APPENDIX\n", False)


SLIDES = [
    r"\documentclass{beamer}",
    r"\begin{document}",
    r"\begin{frame}{One}",
    "a",
    r"\end{frame}",
    "",
    r"\begin{frame}{Two}",
    "b",
    r"\end{frame}",
    r"\end{document}",
]
NEW_FRAME = [r"\begin{frame}{New}", "x", r"\end{frame}"]
ROUNDIMAGE = r"\roundimage{example-image-16x9}"


@requires_nvim
async def test_insert_frame_lands_after_the_enclosing_frame_with_the_cursor_on_its_begin_line(neovim_home, tmp_path):
    file = tmp_path / "main.tex"
    file.write_text("\n".join(SLIDES) + "\n")
    async with _editing(file, neovim_home, _store) as session:
        # Over RPC: typed keys could move the cursor after the insert
        await session._rpc.request("nvim_win_set_cursor", 0, [4, 0])

        await session.insert_frame("\n".join(NEW_FRAME) + "\n")
        inserted = [*SLIDES[:5], "", *NEW_FRAME, *SLIDES[5:]]
        assert await session._rpc.request("nvim_eval", "[getline(1, '$'), line('.')]") == [inserted, 7]


@requires_nvim
@pytest.mark.parametrize(
    ("cursor", "expected", "landed"),
    [
        (1, [r"\roundimage{imgs/100%.png}", "text"], 1),
        (2, [ROUNDIMAGE, "text", r"\roundimage{imgs/100%.png}"], 3),
    ],
)
async def test_insert_image_fills_the_first_placeholder_on_the_cursor_line_else_inserts_the_reference_below(
    neovim_home, tmp_path, cursor, expected, landed
):
    file = tmp_path / "main.tex"
    file.write_text(f"{ROUNDIMAGE}\ntext\n")
    async with _editing(file, neovim_home, _store) as session:
        await session._rpc.request("nvim_win_set_cursor", 0, [cursor, 0])

        await session.insert_image("imgs/100%.png", "\\roundimage{imgs/100%.png}\n")
        assert await session._rpc.request("nvim_eval", "[getline(1, '$'), line('.')]") == [expected, landed]


@requires_nvim
@pytest.mark.parametrize(("disk", "error"), [(None, "not a readable file"), (b"\xff\xfe\n", "not UTF-8 text")])
async def test_open_file_fails_for_a_file_it_cannot_read_and_stays_on_the_shown_one(neovim_home, tmp_path, disk, error):
    first, second = _two_files(tmp_path)
    if disk is not None:
        second.write_bytes(disk)
    async with _editing(first, neovim_home, _store) as session:
        with pytest.raises(RuntimeError, match=error):
            await session.open_file(str(second), None if disk is None else second)

        assert await session._rpc.request("nvim_eval", "getline(1)") == "intro"


def _clipboard_config(home: Path, *lua: str) -> None:
    """A config like the developer's, `clipboard=unnamedplus` so plain `p` reads the `+` register, then *lua*."""
    (home / "init.lua").write_text("\n".join(['vim.o.clipboard = "unnamedplus"', *lua]))


# User configs whose provider is already in use when the session starts.
_HOST_PROVIDER = [
    'local function host() return { { "from the host" }, "v" } end',
    'vim.g.clipboard = { name = "host", copy = { ["+"] = host, ["*"] = host }, paste = { ["+"] = host, ["*"] = host } }',
    'vim.fn.getreg("+")',
]
_NO_PROVIDER = ["vim.g.loaded_clipboard_provider = 1", 'vim.fn.has("clipboard")']


def _notes(directory: Path, text: str = "abc\n") -> Path:
    file = directory / "notes.md"
    file.write_text(text)
    return file


@requires_nvim
@pytest.mark.parametrize(
    ("yank", "text"), [(b"", ["abc"]), (b"yy", ["abc", "abc"]), (b"yl", ["aabc"])], ids=["nothing yanked", "line", "character"]
)
async def test_clipboard_error_shows_the_message_and_pastes_the_last_yank(neovim_home, tmp_path, yank, text):
    _clipboard_config(neovim_home)
    file = _notes(tmp_path)

    async def read_clipboard(path: str) -> str:
        raise ClipboardError("Clipboard access denied")

    async with _editing(file, neovim_home, _store, read_clipboard=read_clipboard) as session:
        session.write_input(yank + b'"+p')

        await _evaluates_to(session, "getline(1, '$')", text)
        await _shows(session, "Clipboard access denied")


@requires_nvim
async def test_no_answer_pastes_nothing_after_the_timeout_and_stops_waiting(neovim_home, tmp_path, monkeypatch):
    monkeypatch.setattr(neovim_session, "_CLIPBOARD_SECONDS", 0.3)
    _clipboard_config(neovim_home)
    file = _notes(tmp_path)
    stopped = asyncio.Event()

    async def read_clipboard(path: str) -> str:
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        return ""

    async with _editing(file, neovim_home, _store, read_clipboard=read_clipboard) as session:
        session.write_input(b'"+p')

        await _shows(session, "Clipboard did not answer")
        assert await session._rpc.request("nvim_eval", "[getline(1, '$'), &modified]") == [["abc"], 0]
        assert stopped.is_set()


@requires_nvim
@pytest.mark.parametrize("user_config", [_HOST_PROVIDER, _NO_PROVIDER], ids=["provider of its own", "no provider"])
async def test_the_browsers_clipboard_replaces_the_provider_of_the_users_config(neovim_home, tmp_path, user_config):
    _clipboard_config(neovim_home, *user_config)
    file = _notes(tmp_path)

    async def read_clipboard(path: str) -> str:
        return "XY"

    async with _editing(file, neovim_home, _store, read_clipboard=read_clipboard) as session:
        session.write_input(b'"+p')
        await _evaluates_to(session, "getline(1, '$')", ["aXYbc"])

        session.write_input(b"p")
        await _evaluates_to(session, "getline(1, '$')", ["aXYXYbc"])


@requires_nvim
async def test_requests_are_answered_while_a_paste_waits_for_the_browser(neovim_home, tmp_path):
    _clipboard_config(neovim_home)
    file = _notes(tmp_path)
    asking, answer = asyncio.Event(), asyncio.Event()

    async def read_clipboard(path: str) -> str:
        asking.set()
        await answer.wait()
        return "XY"

    async with _editing(file, neovim_home, _store, read_clipboard=read_clipboard) as session:
        session.write_input(b'"+p')
        await asyncio.wait_for(asking.wait(), 10)

        await asyncio.wait_for(session.set_text("abc\ndef\n", str(file)), 5)
        answer.set()

        await _evaluates_to(session, "getline(1, '$')", ["aXYbc", "def"])


class _Browser:
    """The browser's end of the session websocket, driven by the test."""

    def __init__(self) -> None:
        self.headers = {"origin": "http://localhost:2999"}
        self.client_state = WebSocketState.CONNECTED
        self._incoming: asyncio.Queue[dict] = asyncio.Queue()
        self._frames: asyncio.Queue[dict] = asyncio.Queue()
        self.terminal = bytearray()
        self.closed: int | None = None

    async def accept(self) -> None:
        pass

    async def close(self, code: int = 1000) -> None:
        self.closed = code

    async def receive_json(self) -> dict:
        return json.loads((await self._incoming.get())["text"])

    async def receive(self) -> dict:
        return await self._incoming.get()

    async def send_json(self, frame: dict) -> None:
        await self._frames.put(frame)

    async def send_bytes(self, data: bytes) -> None:
        self.terminal += data

    def send(self, frame: dict) -> None:
        self._incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(frame)})

    def type(self, keys: bytes) -> None:
        self._incoming.put_nowait({"type": "websocket.receive", "bytes": keys})

    def leave(self) -> None:
        self._incoming.put_nowait({"type": "websocket.disconnect"})

    async def next_frame(self, kind: str) -> dict:
        """The next frame of type *kind*, skipping the others."""

        async def receive() -> dict:
            while (frame := await self._frames.get())["type"] != kind:
                pass
            return frame

        return await asyncio.wait_for(receive(), 10)

    async def frames(self, count: int) -> list[dict]:
        return [await asyncio.wait_for(self._frames.get(), 10) for _ in range(count)]

    async def silent(self, seconds: float = 0.3) -> None:
        await asyncio.sleep(seconds)
        assert self._frames.empty(), f"unexpected frame {self._frames.get_nowait()}"

    async def shows(self, text: str) -> None:

        async def holds() -> bool:
            return text.encode() in self.terminal

        await _until(holds)


@contextlib.asynccontextmanager
async def _browsing(monkeypatch, file: Path, **opening):
    """A browser that opened *file*, or what *opening* says instead, once Neovim is connected."""
    monkeypatch.setattr(websocket_origin, "CORS_ORIGINS", ["*"])
    browser = _Browser()
    serving = asyncio.create_task(neovim_route.neovim_session(browser, request_identity(), mounted_roots(file.parent)))
    document = {"path": str(file), "filename": file.name, "content": file.read_text()}
    browser.send({"type": "open", **document, **opening, "rows": 24, "cols": 80})
    try:
        # A message frame is only shown once Neovim is connected, which is when the clipboard is the browser's
        browser.send({"type": "message", "text": "Connected"})
        await browser.shows("Connected")
        yield browser
    finally:
        browser.leave()
        await asyncio.wait_for(serving, 10)


@requires_nvim
async def test_paste_asks_the_browser_for_the_shown_file_and_pastes_its_answer(neovim_home, tmp_path, monkeypatch):
    _clipboard_config(neovim_home)
    file = _notes(tmp_path)
    async with _browsing(monkeypatch, file) as browser:
        browser.type(b'"+p:w\r')

        read = await browser.next_frame("clipboard_read")
        assert read["path"] == str(file)
        browser.send({"type": "clipboard", "id": read["id"], "text": "XY"})

        save = await browser.next_frame("save")
        assert (save["content"], save["base"]) == ("aXYbc\n", "abc\n")
        browser.send({"type": "saved", "id": save["id"], "content": save["content"]})



@requires_nvim
async def test_edit_frames_reach_the_shown_file_and_frames_that_fit_no_message_are_ignored(neovim_home, tmp_path, monkeypatch):
    file = _notes(tmp_path)
    async with _browsing(monkeypatch, file) as browser:
        browser.send({"type": "insert_lines", "text": 5})
        browser.send({"type": "insert_image", "path": "imgs/cat.png"})
        browser.send({"type": "teleport"})
        browser.send({"type": "insert_lines", "text": "kept"})
        await browser.shows("kept")
        browser.send({"type": "insert_image", "path": "imgs/cat.png", "reference": "\\roundimage{imgs/cat.png}"})
        await browser.shows("imgs/cat.png")
        browser.send({"type": "insert_frame", "text": "\n".join(NEW_FRAME)})
        await browser.shows("{New}")
        browser.type(b":w\r")

        save = await browser.next_frame("save")
        assert save["content"] == "abc\nkept\n\\roundimage{imgs/cat.png}\n\n" + "\n".join(NEW_FRAME) + "\n"
        browser.send({"type": "saved", "id": save["id"], "content": save["content"]})


@requires_nvim
async def test_show_passage_marks_text_and_peeks_without_moving_the_cursor(neovim_home, tmp_path):
    file = tmp_path / "a.md"
    file.write_text("first\n" + "x\n" * 90 + "the passage\n")
    async with _editing(file, neovim_home, _store) as session:
        marks = "luaeval('#vim.api.nvim_buf_get_extmarks(0, vim.api.nvim_create_namespace(\"gigachad_passage\"), 0, -1, {})')"
        view = "[line('w0'), line('.')]"

        await session.show_passage(str(file), ((91, 4), (91, 11)))
        assert await session._rpc.request("nvim_eval", marks) == 1
        assert (await session._rpc.request("nvim_eval", "line('w$')")) >= 92

        await session.show_passage(str(file), None)
        assert await session._rpc.request("nvim_eval", marks) == 0
        assert await session._rpc.request("nvim_eval", view) == [1, 1]

        # The user moved on while a passage showed: the view stays with them
        await session.show_passage(str(file), ((91, 4), (91, 11)))
        session.write_input(b"50G")
        await _evaluates_to(session, "line('.')", 50)
        await session.show_passage(str(file), None)
        assert await session._rpc.request("nvim_eval", "line('.')") == 50

        # Typing while a passage shows lands at the cursor, not at the passage
        await session.show_passage(str(file), ((91, 4), (91, 11)))
        assert await session._rpc.request("nvim_eval", "line('.')") == 92
        session.write_input(b"iTYPED\x1b")
        await _evaluates_to(session, "getline(50)", "TYPEDx")
        assert await session._rpc.request("nvim_eval", "getline(92)") == "the passage"
        await session.show_passage(str(file), None)
        assert await session._rpc.request("nvim_eval", "line('.')") == 50

        # Text that is not there any more is left alone
        await session.show_passage(str(file), ((400, 0), (400, 3)))
        assert await session._rpc.request("nvim_eval", marks) == 0

        # A jump to the very place that is peeked at is a real one
        await session.show_passage(str(file), ((91, 0), (91, 3)))
        await session._rpc.request("nvim_exec_lua", "gigachad_goto_line(92, 0)", [])
        await session.show_passage(str(file), None)
        assert await session._rpc.request("nvim_eval", "line('.')") == 92


@requires_nvim
async def test_show_passage_frames_hold_back_no_key_neovim_waits_for(neovim_home, tmp_path, monkeypatch):
    file = _notes(tmp_path)
    async with _browsing(monkeypatch, file) as browser:
        browser.type(b"r")
        for _ in range(3):
            browser.send({"type": "show_passage", "path": str(file), "first": [0, 0], "last": [0, 1]})
        browser.type(b"Z:w\r")
        # Far below the seconds a request to a waiting Neovim takes to give up
        save = await asyncio.wait_for(browser.next_frame("save"), 5)
        assert save["content"] == "Zbc\n"
        browser.send({"type": "saved", "id": save["id"], "content": save["content"]})


@requires_nvim
async def test_open_file_frame_scrolls_to_its_line_and_leader_v_answers_a_forward_search_frame(neovim_home, tmp_path, monkeypatch):
    file = tmp_path / "main.tex"
    file.write_text("x\n" * 79 + "SYNCTARGET\n" + "x\n" * 20)
    async with _browsing(monkeypatch, file) as browser:
        browser.send({"type": "open_file", "path": str(file), "line": 80})
        await browser.shows("SYNCTARGET")

        browser.type(b"82G\\v")
        assert await browser.next_frame("forward_search") == {"type": "forward_search", "path": str(file), "line": 82}


SHIFT_ENTER, CTRL_ENTER = b"\x1b[13;2u", b"\x1b[13;5u"  # what the browser sends, Neovim reads them as <S-CR> and <C-CR>
# Also read by the frontend's tests of the notebook text
NOTEBOOK_TEXT_CASES = json.loads((Path(__file__).parent / "support" / "notebook_text_cases.json").read_text())
NOTEBOOK_TEXT = "# %%\nimport os\nx = 1\n\n# %% [markdown]\n# # Title\n\n# %%\nprint(os.sep)\n"


def _notebook(directory: Path) -> tuple[Path, Path]:
    """A notebook in a new `project` folder of *directory* and the virtual name of its text beside it."""
    notebook = directory / "project" / "analysis.ipynb"
    notebook.parent.mkdir()
    notebook.write_text("{}")
    return notebook, Path(f"{notebook}.py")


@contextlib.asynccontextmanager
async def _notebook_text(home: Path, text_name: Path, save=_store, on_run_cell=None):
    """A connected session on `NOTEBOOK_TEXT` under the virtual name *text_name*."""
    session = NeovimSession.spawn(
        text_name.name, NOTEBOOK_TEXT, rows=24, cols=80, cwd=home, path=str(text_name), notebook=text_name
    )
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, lambda text: None, None, None, None, on_run_cell), 15)
        yield session
    finally:
        await session.close()
        await drain


@pytest.mark.parametrize(
    ("path", "named"),
    [
        ("project/nb.ipynb.py", "nb.ipynb.py"),
        ("project/../project/nb.ipynb.jl", "nb.ipynb.jl"),
        ("project/missing.ipynb.py", None),
        ("project/sub/../../outside/nb.ipynb.py", None),
        ("project/nb.ipynb", None),
        ("project/nb.ipynb.toolongext", None),
        ("project/nb.ipynb.p y", None),
        ("project/notes.md.py", None),
    ],
)
def test_only_a_notebook_text_beside_a_notebook_under_the_file_roots_gets_a_buffer_name(tmp_path, path, named):
    for folder in ("project", "outside"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "nb.ipynb").write_text("{}")
    (tmp_path / "project" / "notes.md").write_text("")
    roots = mounted_roots(tmp_path / "project")

    expected = (tmp_path / "project").resolve() / named if named else None
    assert neovim_route.notebook_buffer(roots, str(tmp_path / path)) == expected
    assert neovim_route.notebook_buffer(roots, "project/nb.ipynb.py") is None  # relative


@pytest.mark.parametrize("case", NOTEBOOK_TEXT_CASES["extensions"], ids=lambda case: repr(case["extension"]))
def test_the_extensions_the_browser_gives_a_notebook_text_are_accepted(tmp_path, case):
    (tmp_path / "nb.ipynb").write_text("{}")
    buffer_name = neovim_route.notebook_buffer(mounted_roots(tmp_path), f"{tmp_path}/nb.ipynb{case['extension']}")
    assert (buffer_name is not None) == case["isAccepted"]


@requires_nvim
async def test_a_cell_starts_at_the_same_lines_as_in_the_browser(neovim_home, tmp_path):
    cases = NOTEBOOK_TEXT_CASES["cellMarkers"]
    # A cell magic hides the diagnostics of its cell, so the line after each case is reported only when the case starts a cell
    lines = [line for case in cases for line in ("# %%", "%%bash", case["line"], "echo")]
    report_every_line = """
        local buffer, namespace = vim.api.nvim_get_current_buf(), vim.api.nvim_create_namespace("test")
        vim.api.nvim_buf_set_lines(buffer, 0, -1, false, ...)
        local diagnostics = {}
        for row = 0, vim.api.nvim_buf_line_count(buffer) - 1 do diagnostics[row + 1] = { lnum = row, col = 0, message = "error" } end
        vim.diagnostic.set(namespace, buffer, diagnostics)
        return vim.tbl_map(function(diagnostic) return diagnostic.lnum end, vim.diagnostic.get(buffer))
    """
    async with _notebook_text(neovim_home, _notebook(tmp_path)[1]) as session:
        reported_rows = await session._rpc.request("nvim_exec_lua", report_every_line, [lines])

    starting = [case["line"] for index, case in enumerate(cases) if index * 4 + 3 in reported_rows]
    assert starting == [case["line"] for case in cases if case["startsCell"]]


@requires_nvim
async def test_opening_a_notebook_text_without_its_notebook_is_refused(neovim_home, tmp_path, monkeypatch):
    monkeypatch.setattr(websocket_origin, "CORS_ORIGINS", ["*"])
    browser = _Browser()
    serving = asyncio.create_task(neovim_route.neovim_session(browser, request_identity(), mounted_roots(tmp_path)))
    opening = {"path": str(tmp_path / "missing.ipynb.py"), "filename": "missing.ipynb.py", "content": "", "notebook": True}
    browser.send({"type": "open", **opening, "rows": 24, "cols": 80})

    await asyncio.wait_for(serving, 10)
    assert browser.closed == 1003


@contextlib.asynccontextmanager
async def _notebook_text_beside_a_stale_file(home: Path, directory: Path):
    """A session on a notebook text and the texts it saves; a file at its virtual name must stay the only one, unchanged."""
    saved: asyncio.Queue[str] = asyncio.Queue()

    async def save(path: str, text: str, base: str) -> str:
        await saved.put(text)
        return text

    _notebook_file, name = _notebook(directory)
    name.write_text("stale = 1\n")
    async with _notebook_text(home, name, save) as session:
        yield session, name, saved

    assert sorted(path.name for path in name.parent.iterdir()) == ["analysis.ipynb", "analysis.ipynb.py"]
    assert name.read_text() == "stale = 1\n"


EDITED_NOTEBOOK_TEXT = NOTEBOOK_TEXT.replace("import os", "import osx")


@requires_nvim
async def test_a_notebook_text_opens_without_the_file_at_its_virtual_name(neovim_home, tmp_path):
    async with _notebook_text_beside_a_stale_file(neovim_home, tmp_path) as (session, name, _saved):
        state = "[expand('%:p'), getline(1, '$'), &filetype, &swapfile, &undofile, &modified, undotree().seq_last]"
        assert await session._rpc.request("nvim_eval", state) == [str(name), NOTEBOOK_TEXT.splitlines(), "python", 0, 0, 0, 0]
        # Started on an empty placeholder file like `nvim file`, its buffer is gone
        assert await session._rpc.request("nvim_eval", "[argc(), map(getbufinfo(), 'v:val.name')]") == [1, [str(name)]]


@requires_nvim
@pytest.mark.parametrize("command", [b":w\r", b":w!\r", b":up\r"])
async def test_writing_a_notebook_text_saves_it_through_the_caller(neovim_home, tmp_path, command):
    async with _notebook_text_beside_a_stale_file(neovim_home, tmp_path) as (session, name, saved):
        session.write_input(b"2GAx\x1b" + command)
        assert await asyncio.wait_for(saved.get(), 10) == EDITED_NOTEBOOK_TEXT
        await _evaluates_to(session, "[expand('%:p'), &modified]", [str(name), 0])


@requires_nvim
async def test_an_unedited_notebook_text_is_saved_by_a_forced_write_but_not_by_an_update(neovim_home, tmp_path):
    async with _notebook_text_beside_a_stale_file(neovim_home, tmp_path) as (session, _name, saved):
        await _typed(session, b":up\r")
        assert saved.empty()
        await _typed(session, b":w!\r")
        assert await asyncio.wait_for(saved.get(), 10) == NOTEBOOK_TEXT


@requires_nvim
async def test_reloading_a_notebook_text_brings_back_the_saved_text(neovim_home, tmp_path):
    async with _notebook_text_beside_a_stale_file(neovim_home, tmp_path) as (session, _name, saved):
        session.write_input(b"2GAx\x1b:w\r")
        assert await asyncio.wait_for(saved.get(), 10) == EDITED_NOTEBOOK_TEXT
        session.write_input(b"Ay\x1b:e!\r")
        await _evaluates_to(session, "[getline(2), &modified]", ["import osx", 0])


@requires_nvim
@pytest.mark.parametrize("command", [b":1,2w!\r", b":1w >>\r"], ids=["part", "append"])
async def test_writing_a_part_of_a_notebook_text_or_appending_it_is_refused(neovim_home, tmp_path, command):
    async with _notebook_text_beside_a_stale_file(neovim_home, tmp_path) as (session, _name, saved):
        await _typed(session, command)
        assert saved.empty()


@requires_nvim
async def test_saving_a_notebook_text_under_another_name_keeps_its_virtual_name(neovim_home, tmp_path):
    async with _notebook_text_beside_a_stale_file(neovim_home, tmp_path) as (session, name, saved):
        await _typed(session, b":sav! copy.py\r")
        assert await asyncio.wait_for(saved.get(), 10) == NOTEBOOK_TEXT
        await _evaluates_to(session, "expand('%:p')", str(name))

        # No buffer is left under the other name, and Neovim may ask for `:w!`, since the virtual name looks not edited
        for command in (b":e #\r", b"2GAx\x1b:w\r", b":w!\r"):
            await _typed(session, command)
        assert await asyncio.wait_for(saved.get(), 10) == EDITED_NOTEBOOK_TEXT
        await _evaluates_to(session, "[expand('%:p'), &modified]", [str(name), 0])


@requires_nvim
async def test_reading_into_a_notebook_text_takes_other_files_but_not_the_one_at_its_virtual_name(neovim_home, tmp_path):
    async with _notebook_text_beside_a_stale_file(neovim_home, tmp_path) as (session, name, saved):
        await _typed(session, b":sav! copy.py\r")  # the virtual name stays protected after it, too
        assert await asyncio.wait_for(saved.get(), 10) == NOTEBOOK_TEXT

        (neovim_home / "other.txt").write_text("other = 2\n")  # in Neovim's working directory
        name_from_cwd = os.path.relpath(name, neovim_home).encode()
        for command in (b":r\r", b":r %\r", b":r " + name_from_cwd + b"\r", b":3r other.txt\r", b":w!\r"):
            await _typed(session, command)
        assert await asyncio.wait_for(saved.get(), 10) == NOTEBOOK_TEXT.replace("x = 1\n", "x = 1\nother = 2\n")


async def _shows_renamed(browser: _Browser, filename: str) -> None:

    async def renamed() -> bool:
        browser.type(b":echo 'shown:' . expand('%:t')\r")
        await asyncio.sleep(0.1)
        return f"shown:{filename}".encode() in browser.terminal

    await _until(renamed)


@requires_nvim
async def test_renamed_frame_moves_a_file_to_its_new_path_and_merges_with_the_renamed_file(neovim_home, tmp_path, monkeypatch):
    file = _notes(tmp_path, "a\nb\nc\n")
    async with _browsing(monkeypatch, file) as browser:
        renamed = file.rename(file.with_name("ideas.md"))
        renamed.write_text("a\nb\nc\nd\n")
        browser.send({"type": "renamed", "from": str(file), "path": str(renamed)})
        await _shows_renamed(browser, "ideas.md")

        browser.type(b"ggAx\x1b:w\r")
        save = await browser.next_frame("save")
        assert (save["path"], save["content"]) == (str(renamed), "ax\nb\nc\nd\n")
        browser.send({"type": "saved", "id": save["id"], "content": save["content"]})


@requires_nvim
async def test_renamed_frame_gives_a_notebook_text_the_virtual_name_of_the_renamed_notebook(neovim_home, tmp_path, monkeypatch):
    notebook, name = _notebook(tmp_path)
    async with _browsing(monkeypatch, notebook, path=str(name), filename=name.name, content=NOTEBOOK_TEXT, notebook=True) as browser:
        new_name = Path(f"{notebook.rename(notebook.with_name('report.ipynb'))}.py")
        browser.send({"type": "renamed", "from": str(name), "path": str(new_name)})
        await _shows_renamed(browser, new_name.name)

        browser.type(b":w\r")
        save = await browser.next_frame("save")
        assert (save["path"], save["content"]) == (str(new_name), NOTEBOOK_TEXT)
        browser.send({"type": "saved", "id": save["id"], "content": save["content"]})

    assert sorted(path.name for path in name.parent.iterdir()) == ["report.ipynb"]


@requires_nvim
async def test_a_renamed_notebook_text_saves_with_w_although_a_file_exists_at_its_new_name(neovim_home, tmp_path):
    saved: asyncio.Queue[str] = asyncio.Queue()

    async def save(path: str, text: str, base: str) -> str:
        await saved.put(path)
        return text

    notebook, name = _notebook(tmp_path)
    new_name = notebook.with_name("report.ipynb.py")
    new_name.write_text("not the notebook")
    async with _notebook_text(neovim_home, name, save) as session:
        await session.rename(str(name), str(new_name), new_name)
        session.write_input(b":w\r")
        assert await asyncio.wait_for(saved.get(), 10) == str(new_name)

    assert new_name.read_text() == "not the notebook"


@requires_nvim
async def test_a_notebook_text_still_saves_after_a_rename_whose_marking_write_failed(neovim_home, tmp_path):
    saved: asyncio.Queue[str] = asyncio.Queue()

    async def save(path: str, text: str, base: str) -> str:
        await saved.put(path)
        return text

    notebook, name = _notebook(tmp_path)
    new_name = notebook.with_name("report.ipynb.py")
    async with _notebook_text(neovim_home, name, save) as session:
        await session._rpc.request("nvim_command", "set nowrite")
        await session.rename(str(name), str(new_name), new_name)
        await session._rpc.request("nvim_command", "set write")
        session.write_input(b":w!\r")
        assert await asyncio.wait_for(saved.get(), 10) == str(new_name)


@requires_nvim
async def test_a_rename_during_a_save_writes_no_notebook_text_to_the_disk(neovim_home, tmp_path):
    saved: asyncio.Queue[str] = asyncio.Queue()

    async def save(path: str, text: str, base: str) -> str:
        await saved.put(path)
        return text

    notebook, name = _notebook(tmp_path)
    new_name = notebook.with_name("report.ipynb.py")
    new_name.write_text("not the notebook")
    async with _notebook_text(neovim_home, name, save) as session:
        sync = session._documents[str(name)].sync

        async def is_rename_waiting() -> bool:
            return len(sync._waiters or ()) == 1

        async def is_save_waiting() -> bool:
            return len(sync._waiters or ()) == 2

        async with sync:
            rename = asyncio.create_task(session.rename(str(name), str(new_name), new_name))
            await _until(is_rename_waiting)
            session.write_input(b":w\r")
            await _until(is_save_waiting)  # behind the rename, so Neovim is inside BufWriteCmd
        await rename
        assert await asyncio.wait_for(saved.get(), 10) == str(new_name)

    assert new_name.read_text() == "not the notebook"


@requires_nvim
async def test_a_rename_inside_another_autocommand_writes_no_notebook_text_to_the_disk(neovim_home, tmp_path):
    notebook, name = _notebook(tmp_path)
    new_name = notebook.with_name("report.ipynb.py")
    new_name.write_text("not the notebook")
    async with _notebook_text(neovim_home, name) as session:
        wait = "lua vim.g.is_waiting = 1; vim.wait(10000, function() return vim.g.is_renamed end); vim.g.is_waiting = 0"
        await session._rpc.request("nvim_command", f"let g:is_waiting = 0 | autocmd User Wait {wait}")
        session.write_input(b":doautocmd User Wait\r")
        await _evaluates_to(session, "g:is_waiting", 1)
        await session.rename(str(name), str(new_name), new_name)
        await _evaluates_to(session, "g:is_waiting", 1)  # the rename ran inside the autocommand
        await session._rpc.request("nvim_command", "let g:is_renamed = 1")
        await _evaluates_to(session, "g:is_waiting", 0)
        await _evaluates_to(session, "&buftype", "")

    assert new_name.read_text() == "not the notebook"


@requires_nvim
async def test_ctrl_enter_saves_then_runs_the_cell_at_the_cursor_and_a_failed_save_runs_nothing(neovim_home, tmp_path, monkeypatch):
    notebook, name = _notebook(tmp_path)
    async with _browsing(monkeypatch, notebook, path=str(name), filename=name.name, content=NOTEBOOK_TEXT, notebook=True) as browser:
        browser.type(b"3GAz")
        browser.type(CTRL_ENTER)
        save = (await browser.frames(1))[0]
        assert (save["type"], save["path"], save["content"]) == ("save", str(name), NOTEBOOK_TEXT.replace("x = 1", "x = 1z"))
        browser.send({"type": "saved", "id": save["id"], "content": save["content"]})
        assert await browser.frames(1) == [{"type": "run_cell", "path": str(name), "line": 3}]

        browser.type(CTRL_ENTER)
        save = await browser.next_frame("save")
        browser.send({"type": "saved", "id": save["id"], "error": "stale revision"})
        await browser.silent()


@requires_nvim
async def test_shift_enter_runs_the_cell_and_moves_on_to_the_next_cell_appending_one_after_the_last(neovim_home, tmp_path):
    runs: asyncio.Queue[tuple[str, int]] = asyncio.Queue()
    _notebook_file, name = _notebook(tmp_path)
    async with _notebook_text(neovim_home, name, on_run_cell=lambda path, line: runs.put_nowait((path, line))) as session:
        session.write_input(b"2G" + SHIFT_ENTER)
        assert await asyncio.wait_for(runs.get(), 10) == (str(name), 2)
        await _evaluates_to(session, "line('.')", 6)  # past the markdown marker with its kind

        session.write_input(b"i" + SHIFT_ENTER)
        assert await asyncio.wait_for(runs.get(), 10) == (str(name), 6)
        await _evaluates_to(session, "[line('.'), mode()]", [9, "i"])

        session.write_input(SHIFT_ENTER)
        assert await asyncio.wait_for(runs.get(), 10) == (str(name), 9)
        lines = [*NOTEBOOK_TEXT.splitlines(), "", "# %%", ""]
        await _evaluates_to(session, "[getline(1, '$'), line('.'), mode(), &modified]", [lines, 12, "i", 1])


@requires_nvim
async def test_unsaved_markdown_text_is_reported_until_it_agrees_with_the_file(neovim_home):
    reports: asyncio.Queue[tuple[str, str | None]] = asyncio.Queue()
    saved: list[str] = []

    async def save(path: str, text: str, base: str) -> str:
        saved.append(text)
        return text

    def on_unsaved(path: str, text: str | None) -> None:
        reports.put_nowait((path, text))

    async def reported(expected: str | None) -> None:
        while (await asyncio.wait_for(reports.get(), 10)) != ("notes.md", expected):
            pass

    session = NeovimSession.spawn("notes.md", "alpha\n", rows=24, cols=80, cwd=neovim_home)
    drain = asyncio.create_task(_drain(session))
    try:
        await asyncio.wait_for(session.connect(save, lambda text: None, on_unsaved=on_unsaved), 15)
        session.write_input(b"obeta")  # still in insert mode
        await reported("alpha\nbeta\n")
        # An edit made from the unsaved text joins it and stores nothing
        await session.take_edit("alpha\nbeta page\n", "alpha\nbeta\n", "notes.md")
        await reported("alpha\nbeta page\n")
        assert saved == []
        # A change on disk joins the unsaved text too
        await session.set_text("ALPHA\n", "notes.md")
        await reported("ALPHA\nbeta page\n")
        session.write_input(b"\x1b:w\r")
        await reported(None)
        assert saved == ["ALPHA\nbeta page\n"]
        session.write_input(b"ggx")
        await reported("ALPA\nbeta page\n")
        session.write_input(b":e!\r")
        await reported(None)
        # The app asks for a `:w`, which stores nothing twice
        session.write_input(b"ggOnew\x1b")
        await reported("new\nalpha\n")
        assert await session.write("notes.md") is None
        assert len(saved) == 2
        assert await session.write("notes.md") is None
        assert len(saved) == 2
        # An edit that takes the unsaved text back leaves nothing unsaved
        stored = saved[-1]
        session.write_input(b"Gomore\x1b")
        await reported(stored + "more\n")
        await session.take_edit(stored, stored + "more\n", "notes.md")
        await reported(None)
        # A save stores the edit that came right before it
        edit = asyncio.create_task(session.take_edit(stored + "last\n", stored, "notes.md"))
        write = asyncio.create_task(session.write("notes.md"))
        await edit
        assert await write is None
        assert saved[2:] == [stored + "last\n"]
    finally:
        await session.close()
        await drain
