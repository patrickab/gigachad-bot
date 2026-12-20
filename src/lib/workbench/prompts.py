"""The kinds of workbench chat, one per role `workbench-<kind>` (contract workbench-chat).

- The role file `roles/workbench-<kind>.role.md` carries the kind's prompt (`templates/workbench/<kind>.md`); the
  backend renders no prompt
"""

from typing import Literal

ChatKind = Literal["latex", "markdown", "pdf", "canvas", "notebook"]
