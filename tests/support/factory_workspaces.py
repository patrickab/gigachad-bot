"""The factory's answer about a workspace, with the fields the app reads except `base`."""


def workspace_answer(workspace_id: str = "ws-1", **fields: object) -> dict[str, object]:
    """An open workspace as the factory answers it, *fields* replacing its values.

    `base` is left out: it means something only beside a repository whose branch tips the test knows,
    so a test of remembered answers passes `base=...` itself.
    """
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
