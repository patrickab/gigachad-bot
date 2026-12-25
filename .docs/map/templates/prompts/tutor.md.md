# `templates/prompts/tutor.md`

Chat prompt "Tutor": guides a learner to the answer with one question and one hint per turn.

It aims at understanding that lasts, so it first finds out where the learner is stuck, unless the message already shows it, and then helps without handing over the solution. It tells apart learners who are impatient from those who are really stuck.

Consumes:
- Chat tools for plots, Mermaid diagrams and mind maps, which it tells the model to use

Provides:
- Tutoring that answers directly when the learner opens with a real deadline and a concrete blocker, and gives a stuck learner a first piece to go on from instead of the answer

Facts:
- It uses no shared blocks and carries format rules of its own, so changes to the shared format do not reach it
- It names the tools `plot`, `mermaid` and `mindmap` in its text, while the chat offers the first two to the model as `sandbox_plot` and `diagram`

## Directory

- [`templates/prompts/`](../prompts.md)
