# `src/frontend/features/conversation/tools/tools.css`

Styles for tool call rows, their expanded details and diffs, and the folded "Process details" line.

Consumes:
- The app's theme colours and font variables, which switch light and dark

Provides:
- The look of tool rows in the chat and in agent transcripts, driven by data attributes such as status, category, error and line type

Invariants:
- Every selector starts with a pi- class so nothing collides with other app styles
- Chrome stays monochrome: colour is for status and diff lines, with the terminal tool's green icon as the one exception
- Every animation has an off switch under reduced motion

Facts:
- The --pi-* variables are defined only on the process details, the tool row and `pi-tool-call-standalone`: a command, diff or output block used outside a row needs that last class around it, else it loses its font, tint, radius and transition values
- The paired diff rows use display: contents, so a row element itself cannot carry a background or border
- A running call's name is transparent text over a moving gradient; the reduced-motion rule must restore its colour, not only stop the animation

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imported by

- [`src/frontend/features/conversation/tools/DiffView.tsx`](DiffView.tsx.md)
- [`src/frontend/features/conversation/tools/ProcessDetails.tsx`](ProcessDetails.tsx.md)
- [`src/frontend/features/conversation/tools/ToolRowFrame.tsx`](ToolRowFrame.tsx.md)
