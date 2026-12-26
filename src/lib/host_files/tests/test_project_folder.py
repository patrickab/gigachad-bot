"""Which folder is a project's: the linked one, else the mount named like the project."""

import pytest

from lib.host_files.project_folder import belongs_to, project_folder

MOUNT = "/git/frog"
LINKED = "/work/lab"


@pytest.mark.parametrize(
    ("linked_root", "mounts", "folder", "belonging"),
    [
        (LINKED, [MOUNT, LINKED], LINKED, [LINKED]),
        (LINKED, [MOUNT], LINKED, [LINKED]),
        (None, ["/git/other", MOUNT], MOUNT, [MOUNT]),
        (None, ["/git/other"], None, []),
    ],
    ids=["linked", "linked but unmounted", "unlinked with a mount of its name", "neither"],
)
def test_project_folder_and_belonging(linked_root, mounts, folder, belonging) -> None:
    assert project_folder("frog", linked_root, mounts) == folder
    assert [candidate for candidate in {*mounts, LINKED} if belongs_to("frog", linked_root, candidate)] == belonging
