# `templates/workbench/canvas.md`

Instructions for the agent that answers questions about a whiteboard canvas beside it.

Consumes:
- A first message `Canvas: <name>` and the screenshots the user sends

Provides:
- The prompt of the workbench role for canvases

Invariants:
- The wording of the first message must match what the app sends

Facts:
- The agent knows only the captured parts of the canvas: it cannot open or change the canvas itself

## Directory

- [`templates/workbench/`](../workbench.md)
