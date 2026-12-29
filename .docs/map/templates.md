# `templates`

Texts and documents the app starts from: LaTeX templates, chat prompts, diagram guidance and document-agent prompts.

These are content rather than program code. A LaTeX document created from a template gets its own copy of the skeleton and the theme or design files, so a later fix to those does not reach existing documents; style guides and ready-made slides are read from here. The chat prompts, from which a user picks how a model answers, are copied into the user's own stored prompts once, when there are none yet, so a later change here does not reach users who have them; the workbench prompts are added by the app itself, through the agent roles, when a chat opens beside a document. The guidance on when to draw a diagram reaches agent threads as a context file of their base role, and the plain model chat appends it to its system prompt for a turn marked as drawing diagrams.

## Where to change

- Change what the agent beside an open document may do: `templates/workbench`
- Reword teaching or format rules shared by several chat prompts, for users without stored prompts: `templates/prompts/_blocks`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                   | Description |
| -------------------------------------- | --- |
| [`latex/`](templates/latex.md)         | Starting templates for the LaTeX documents users create in the app: draft talks, polished slide decks and letters. |
| [`prompts/`](templates/prompts.md)     | The system prompts a user can choose for a chat, each setting how the model answers: as tutor, critic, article writer. |
| [`thread/`](templates/thread.md)       | Prompt text that tells the models in chats and agent threads about drawing diagrams. |
| [`workbench/`](templates/workbench.md) | Instructions for the AI agents that work beside an open document in the app, one prompt per document type. |

## Imports from

- [`src/lib/host_files/`](src/lib/host_files.md)
