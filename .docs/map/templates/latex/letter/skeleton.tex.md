# `templates/latex/letter/skeleton.tex`

Starting document of a new German business letter: recipient, subject, greeting, text and closing.

It becomes the main file of a new letter. Beside the content it sets the font size, paragraph spacing and text margins; the rest of the look and the sender come from two option files beside it.

Consumes:
- The design in `layout.lco` and the sender in `sender.lco`

Provides:
- A letter laid out by the German standard DIN 5008, whose address fits a window envelope

Invariants:
- The option files load in the order DIN positions, design, sender, so the design can override the standard positions

Facts:
- The language is fixed to German through babel

## Directory

- [`templates/latex/letter/`](../letter.md)
