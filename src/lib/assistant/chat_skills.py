"""The skills a plain chat offers: a message that opens with `$<name>` runs with that skill's instructions as its system prompt.

They are the app's own, apart from the user's skill library, whose skills are written for agents with tools and files.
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
    # What a call without words of its own asks for.
    default_request: str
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
# Up to the last end mark, so that the text of an attached file never calls a skill.
_ATTACHED_FILES = re.compile(r"\*\*Attached files:\*\*\n.*\n## END\n\n", re.DOTALL)
_CALL = re.compile(r"\$(?P<name>[\w-]+)(?:\s+(?P<request>.*))?", re.DOTALL)


def split_attached_files(message: str) -> tuple[str, str]:
    """The block of attached files the browser puts ahead of a message, empty for none, and the text the user typed."""
    block = found.group() if (found := _ATTACHED_FILES.match(message)) else ""
    return block, message[len(block) :]


def called_skill(message: str) -> tuple[ChatSkill, str] | None:
    """The skill the typed text of *message* opens with and what it asks of it, attached files included. None when it calls none."""
    attached_files, typed_text = split_attached_files(message)
    if (call := _CALL.fullmatch(typed_text.strip())) is None:
        return None
    skill = next((skill for skill in CHAT_SKILLS if skill.name == call["name"]), None)
    if skill is None:
        return None
    request = (call["request"] or "").strip() or skill.default_request
    return skill, attached_files + request
