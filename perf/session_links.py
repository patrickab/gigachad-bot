"""Tells what a session of the factory's agents belonged to: supervisor, wave, plan, workspace and the factory's commit.

- Consumes the factory's folder below `user_pi_agent_dir()`: `agents`, `tasks`, `waves`, `workspaces` and the launches
  in `run-facts` (types: packages/agent-factory/src/base/run-facts.ts), which name commits since 2026-12-15
- Provides `FactoryLinks.load` to read them once and `FactoryLinks.of` to link one session
- The factory often knows a session by another id than Pi. That id then stands in the session's folder or in its name
- An id counts only for an agent of the same role: a wave's id is also its orchestrator's session, and stands in the
  folder of every coder of that wave
- Links rest on ids, names and branches that match exactly; what none of them tells stays None
"""

from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any

Record = dict[str, Any]  # one JSON object as the factory wrote it

_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
# By role in the factory's records; an explainer's session lies among those of the scouts.
_SESSION_ROLES = {"explainer": "scout", "committer": "other"}
_KIND_OF_ROLE = {"coder": "task", "documenter": "task", "architect": "plan", "orchestrator": "wave"}


@dataclass(frozen=True)
class SessionLinks:
    """What one session belonged to."""

    supervisor_type: str | None = None  # `wave`, `plan`, `workspace`, `task` or `session`
    supervisor_id: str | None = None
    origin_session: str | None = None  # the user's session that started the work
    wave: str | None = None
    plan: str | None = None
    workspace: str | None = None
    launches: list[tuple[datetime, str]] = field(default_factory=list)  # time and factory commit, oldest first

    def release_at(self, called_at: datetime) -> str | None:
        """Return the factory's commit that ran the agent at that time."""
        launch_count = bisect_right(self.launches, called_at, key=lambda launch: launch[0])
        return self.launches[launch_count - 1][1] if launch_count else None


@dataclass
class FactoryLinks:
    """The factory's records, by the ids and names a session may be found with."""

    agents: dict[tuple[str, str], Record] = field(default_factory=dict)  # by role and session and by handle such as `coder:<task>`
    tasks: dict[str, Record] = field(default_factory=dict)  # by id and by session
    task_of_branch: dict[str, Record | None] = field(default_factory=dict)  # None: several tasks had that branch
    waves: dict[str, Record] = field(default_factory=dict)
    workspaces: dict[str, Record] = field(default_factory=dict)
    launches: dict[tuple[str, str], list[Record]] = field(default_factory=dict)  # by role and session and by handle

    @classmethod
    def load(cls, factory_folder: Path) -> "FactoryLinks":
        links = cls()
        for path in (factory_folder / "agents").glob("*.jsonl"):
            for agent in _records(path):
                role = _session_role(agent["role"])
                links.agents[role, agent["handle"]] = agent
                if session := agent.get("session"):
                    links.agents[role, session["id"]] = agent
        for path in (factory_folder / "tasks").glob("*.json"):
            for task in _records(path):
                links._add_task(task)
        for path in (factory_folder / "waves").glob("*/wave.jsonl"):
            if created := next(_records(path), None):
                links.waves[path.parent.name] = created.get("data", {})
        for path in (factory_folder / "workspaces").glob("*.json"):
            for workspace in _records(path):
                links.workspaces[workspace["id"]] = workspace
        for path in (factory_folder / "run-facts").rglob("*.jsonl"):
            for launch in _records(path, containing='"fact":"launch"'):
                for name in (launch["session"], launch["agent"]):
                    links.launches.setdefault((_session_role(launch["role"]), name), []).append(launch)
        return links

    def _add_task(self, task: Record) -> None:
        self.tasks[task["id"]] = task
        if session := task.get("sessionId"):
            self.tasks[session] = task
        if branch := task.get("branch"):
            self.task_of_branch[branch] = None if branch in self.task_of_branch else task

    def of(self, path: Path, header: Record, role: str, worked_for: str | None) -> SessionLinks:
        """Link the session at `path` with that header; `worked_for` is the id in the session's name."""
        folder = str(header.get("cwd") or "")
        # Pi's own id first: only without a match do the ids of its folders tell more.
        names = [str(header["id"]), *_UUID.findall(f"{path} {folder}")]
        if worked_for is not None:
            names.append(f"{role}:{worked_for}")
        agent = next((self.agents[role, name] for name in names if (role, name) in self.agents), {})
        task = (
            next((self.tasks[name] for name in names if name in self.tasks), None) or self.task_of_branch.get(Path(folder).name) or {}
        )
        launches = sorted(
            (launch for name in dict.fromkeys(names) for launch in self.launches.get((role, name), [])),
            key=lambda launch: launch["at"],
        )

        caller = agent.get("caller") or self._caller_by_name(role, worked_for, task)
        kind, caller_id = caller.get("kind"), caller.get("id")
        if kind == "task":
            task = self.tasks.get(caller_id, task)
        launch = launches[-1] if launches else {}
        wave = (caller_id if kind == "wave" else None) or task.get("wave") or launch.get("wave")
        wave_record = self.waves.get(wave or "", {})
        workspace = caller_id if kind == "workspace" else None
        workspace_record = self.workspaces.get(workspace or "", {})
        return SessionLinks(
            supervisor_type=kind,
            supervisor_id=caller_id,
            origin_session=(caller_id if kind == "session" else None)
            or task.get("origin")
            or wave_record.get("origin")
            or workspace_record.get("thread"),
            wave=wave,
            plan=(caller_id if kind == "plan" else None) or task.get("plan") or wave_record.get("plan") or launch.get("plan"),
            workspace=workspace,
            launches=[(datetime.fromisoformat(launch["at"]), launch["release"]) for launch in launches if launch.get("release")],
        )

    def _caller_by_name(self, role: str, worked_for: str | None, task: Record) -> Record:
        """Name the caller as the factory's agent records do, for a session that has none."""
        if role == "reviewer" and worked_for in self.waves:
            return {"kind": "wave", "id": worked_for}
        if role == "reviewer" and worked_for in self.workspaces:
            return {"kind": "workspace", "id": worked_for}
        kind = _KIND_OF_ROLE.get(role)
        caller_id = task.get("id") if kind == "task" else worked_for
        return {"kind": kind, "id": caller_id} if kind and caller_id else {}


def _session_role(role: str) -> str:
    """Return the role `perf.tool_calls` gives that agent's session."""
    return _SESSION_ROLES.get(role, role)


def _records(path: Path, containing: str = "") -> Iterator[Record]:
    """Read one record per line, or the only one of a `.json` file; skip what is damaged, as the factory's readers do."""
    is_damaged = False
    try:
        with path.open(encoding="utf-8", errors="replace") as file:
            # A last line without its end is still being written.
            texts = [file.read()] if path.suffix == ".json" else (line for line in file if line.endswith("\n"))
            for text in texts:
                if not text.strip() or containing not in text:
                    continue
                record = _json_object(text)
                if record is not None:
                    yield record
                elif not is_damaged:
                    is_damaged = True
                    print(f"Skipped a damaged record of the factory in {path}")
    except FileNotFoundError:
        return  # The factory removed it since it was listed.


def _json_object(text: str) -> Record | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None
