# `src/frontend/components/diagram/DiagramLine.css`

Styles diagram connections: widths, halo, dashes, travelling dots and the pressable area.

Consumes:
- Stroke scale and line zoom variables

Provides:
- The looks of normal, lit, dimmed and selected lines

Facts:
- The press area stays under twice the routes' gap of 12, so a mouse on one of two parallel lines never presses the other; touch gets a wider one
- Labels sit above every card, also above a selected one that React Flow lifts

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imported by

- [`src/frontend/components/diagram/DiagramLine.tsx`](DiagramLine.tsx.md)
