# `src/frontend/packages/chat-ui/src/hints.css`

Styles of the letter labels shown on clickable elements for keyboard navigation.

Consumes:
- The host's color, shadow and font tokens, each with a fallback: system colors, and the system's monospace font

Provides:
- The look of the label layer that the click-hints script creates

Invariants:
- The layer takes no pointer events, so clicks reach the page below
- It imports nothing, so it can be copied with its script into any web app

Facts:
- The container is a popover: its rules must override the browser's default popover box, which is centered, bordered and opaque

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
