# `templates/prompts/tutor.md`

Chat prompt "Tutor": guides a learner to understand and answer by themselves instead of handing out solutions.

It first finds out where the learner is stuck, unless the message already shows it, then moves one step per turn with one question and a small aid. It tells impatient learners from really stuck ones.

Consumes:
- The chat's `show_plot` tool, and `mermaid` and `markmap` code blocks that the app draws

Provides:
- Tutoring that answers directly when the learner opens with a real deadline and a concrete blocker
- Flashcards, quizzes, outlines and timelines made on request without withholding

Invariants:
- The tool it names must match what the chat offers; `tests/test_prompt_store.py` covers the tools this prompt names

Facts:
- It uses no shared blocks and has format rules of its own, so changes to shared blocks do not reach it
- An edit does not reach a user who already has a stored prompt collection: shipped prompts are seeded only without one

## Directory

- [`templates/prompts/`](../prompts.md)
