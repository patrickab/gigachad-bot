# `templates/thread`

Prompt text that tells the models in chats and agent threads about drawing diagrams.

The app draws mermaid diagrams and mind maps in a model's answers, and this text says when one is worth drawing. The base role of agent threads (`roles/thread.role.md`, which the other roles include) lists it as a context file, and the plain model chat appends it to its system prompt for a turn marked as drawing diagrams.

## Parent

- [`templates/`](../templates.md)

## Contents

| Name                                         | Description |
| -------------------------------------------- | --- |
| [`diagrams.md`](thread/diagrams.md.md)       | Prompt text telling models in chats and agent threads when and how to reply with a diagram or mind map. |
| [`session-log.md`](thread/session-log.md.md) | ? |
