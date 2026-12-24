# `templates/latex/letter/layout.lco`

Design of the letter template: one font, sender block at the top right, no fold marks or lines.

It is an option file for KOMA-Script's letter class and changes how a German standard letter (DIN 5008) looks. Design and sender are separate files, so either can change alone.

Consumes:
- The sender's name, address, phone and mail, set in the sender file

Provides:
- The look of every letter, with address and text on one left edge at 25 mm

Invariants:
- The address position of 25 mm equals the text margin set in the skeleton; changing one alone breaks the shared left edge
- The address must stay inside the area of a window envelope, 20 to 110 mm from the left

Facts:
- The subject is printed without the usual "Betreff:" label
- The head prints phone and mail unconditionally, each on its own line

## Directory

- [`templates/latex/letter/`](../letter.md)
