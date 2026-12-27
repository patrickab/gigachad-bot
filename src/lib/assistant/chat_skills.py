"""The skills a plain chat offers: a message opening with `$<name>` runs with that skill's instructions as its system prompt.

They are the app's own and not part of the user's skill library, whose skills are written for agents with tools and files.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from lib.assistant.non_user_prompts import SYS_OCR_TEXT_EXTRACTION


@dataclass(frozen=True)
class ChatSkill:
    name: str
    description: str
    instructions: str
    # The request of a call without words of its own.
    default_request: str
    # Reads the attached images: a chat model that cannot see them hands the turn to the user's vision model.
    needs_vision: bool = False


CHAT_SKILLS = (
    ChatSkill(
        "latex-ocr",
        "Extract the text and LaTeX of the attached image",
        SYS_OCR_TEXT_EXTRACTION,
        "Extract all text and LaTeX from this image.",
        needs_vision=True,
    ),
)
# What the browser puts ahead of the typed text (`composeUserMessage` in `src/frontend/features/chat/attachments.ts`). Up to
# the last end mark, so that the text of an attached file never calls a skill.
_ATTACHED_FILES = re.compile(r"\*\*Attached files:\*\*\n.*\n## END\n\n", re.DOTALL)
_CALL = re.compile(r"\$(?P<name>[\w-]+)(?:\s+(?P<request>.*))?", re.DOTALL)


def called_skill(message: str) -> tuple[ChatSkill, str] | None:
    """The skill the typed text of *message* opens with and what it asks of it, attached files included. None when it calls none."""
    files = found.group() if (found := _ATTACHED_FILES.match(message)) else ""
    if (call := _CALL.fullmatch(message[len(files) :].strip())) is None:
        return None
    skill = next((skill for skill in CHAT_SKILLS if skill.name == call["name"]), None)
    return None if skill is None else (skill, files + ((call["request"] or "").strip() or skill.default_request))
