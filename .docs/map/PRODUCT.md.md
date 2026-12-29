# `PRODUCT.md`

Product brief: who the app is for, what it should feel like, and the design principles its interface follows.

Written for whoever designs or changes the interface. It explains the restrained, single-hue look and names what the app must not resemble.

Provides:
- The reasons behind the colour system: base role tokens, blended derivations, then component classes

Invariants:
- The brief rules out an accent hue: interactive states are shown by surface shifts, red is reserved for destructive actions; the stylesheet still defines a yellow warning colour and green and red diff colours
- Dark and light themes share the same token names and elevation logic; the values behind the names differ
- Components use role tokens instead of raw hex or raw zinc values; the pen colours of the canvas are raw hex

Facts:
- Its product purpose names only chat, web search and OCR, which is narrower than the app, which also has coding agents and document editors
- No formal accessibility target is set; readable text, visible focus, visible dividers and respect for reduced motion are the stated minimum
- The user it describes is one keyboard-first power user on a personal Linux machine, not a team

## Directory

- [`.`](../module-map.md)
