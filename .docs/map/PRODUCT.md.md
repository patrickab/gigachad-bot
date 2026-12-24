# `PRODUCT.md`

Product brief: who the app is for, what it should feel like, and the design principles its interface follows.

Written for whoever designs or changes the interface. It explains the restrained, single-hue look and names what the app must not resemble.

Provides:
- The reasons behind the colour system: base role tokens, blended derivations, then component classes

Invariants:
- No accent hue anywhere: interactive states are shown by surface shifts, red is reserved for destructive actions
- Dark and light themes share the same token names and elevation logic; only polarity and warmth change
- Components use role tokens, never raw hex or raw zinc values

Facts:
- No formal accessibility target is set; readable text, visible focus, visible dividers and respect for reduced motion are the stated minimum
- The user it describes is one keyboard-first power user on a personal Linux machine, not a team

## Directory

- [`.`](../module-map.md)
