# `templates/prompts/tutor.md`

Chat prompt "Tutor": guides a learner to the answer with one question and one hint per turn.

It aims at understanding that lasts, so it first finds out where the learner is stuck and then helps without handing over the solution. It tells apart learners who are impatient from those who are really stuck.

Consumes:
- Chat tools for plots, Mermaid diagrams and mind maps, which it tells the model to use

Provides:
- Tutoring that gives in to a request for the answer only when the learner is stuck or states a real deadline at the start

Facts:
- It uses no shared blocks and carries format rules of its own, so changes to the shared format do not reach it
- It names the tools `plot`, `mermaid` and `mindmap` in its text: renaming one of them needs a change here

## Directory

- [`templates/prompts/`](../prompts.md)
