# `templates/prompts/tutor.md`

Chat prompt "Tutor": guides a learner to the answer with one question and one hint per turn.

It aims at understanding that lasts, so it first finds out where the learner is stuck, unless the message already shows it, and then helps without handing over the solution. It tells apart learners who are impatient from those who are really stuck.

Consumes:
- The chat's tools for plots, Mermaid diagrams and mind maps, by their catalogue names and behaviour: they take no content and draw from the conversation, and a mind map ends the turn

Provides:
- Tutoring that answers directly when the learner opens with a real deadline and a concrete blocker, and gives a stuck learner a first piece to go on from instead of the answer

Invariants:
- A single word in backticks is a tool name of the chat's catalogue: `tests/test_prompt_store.py` reads the tool names that way

Facts:
- It uses no shared blocks and carries format rules of its own, so changes to the shared format do not reach it
- An edit here does not reach users who already have stored prompts: the shipped files are copied once

## Directory

- [`templates/prompts/`](../prompts.md)
