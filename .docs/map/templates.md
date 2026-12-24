# `templates`

Texts and documents the app starts from: LaTeX templates, selectable chat prompts and prompts for document agents.

These are content rather than program code. New LaTeX documents get their own copy of a template, so a later fix here does not reach existing documents. The chat prompts are the ones a user picks to set how a model answers, while the workbench prompts are added by the app itself, through the agent roles, when a chat opens beside a document.

## Where to change

- Change what the agent beside an open document may do: `templates/workbench`
- Reword teaching or format rules shared by several chat prompts: `templates/prompts/_blocks`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                   | Description |
| -------------------------------------- | --- |
| [`latex/`](templates/latex.md)         | Starting templates for the LaTeX documents users create in the app: draft talks, polished slide decks and letters. |
| [`prompts/`](templates/prompts.md)     | The system prompts a user can choose for a chat, each setting how the model answers: as tutor, critic, article writer. |
| [`workbench/`](templates/workbench.md) | Instructions for the AI agents that work beside an open document in the app, one prompt per document type. |

## Imports from

- [`src/lib/`](src/lib.md)
