# `templates/workbench/canvas.md`

Instructions for the agent that answers questions about a whiteboard canvas beside it.

Consumes:
- A first message `Canvas: <name>` and the screenshots the user sends

Provides:
- The prompt of the workbench role for canvases

Invariants:
- The wording of the first message must match what the app sends

Facts:
- The prompt tells the agent that it sees only the captured parts of the canvas; its role still has file tools, and the app also opens this chat for a canvas that is a file on disk

## Directory

- [`templates/workbench/`](../workbench.md)
