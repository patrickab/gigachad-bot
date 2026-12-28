"""The factory's answer about a workspace, as far as the app reads it."""


def workspace_answer(workspace_id: str = "ws-1", **fields: object) -> dict[str, object]:
    """An open workspace as the factory answers it, *fields* replacing its values."""
    answer = {
        "id": workspace_id,
        "repo": "repo",
        "title": "work",
        "branch": "ws/work",
        "target": "master",
        "path": "/worktrees/work",
        "state": "open",
        "behind": 0,
        "conflict": None,
        "lastLand": None,
        "review": None,
    }
    return answer | fields
