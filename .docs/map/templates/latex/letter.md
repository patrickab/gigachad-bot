# `templates/latex/letter`

LaTeX template for German business letters (DIN 5008) with the sender's details already filled in.

A new letter starts from the skeleton, which holds the content (recipient, subject, greeting and text) and also sets the font size, paragraph spacing, text margins and language. The design and the sender are two separate files copied beside it, so either can change alone. The skeleton loads the standard DIN positions first, then the design, then the sender, so the design can override the standard. It does not build when one of the two files is missing. Because each letter has its own copies, a change here reaches only letters created afterwards.

## Where to change

- Change the sender's address, contact data or signature for new letters: `templates/latex/letter/sender.lco`
- Move the address or the left text edge, which must stay equal: `templates/latex/letter/layout.lco`, `templates/latex/letter/skeleton.tex`

## Parent

- [`templates/latex/`](../latex.md)

## Contents

| Name                                       | Description |
| ------------------------------------------ | --- |
| [`layout.lco`](letter/layout.lco.md)       | Design of the letter template: one font, sender block at the top right, no fold marks or lines. |
| [`sender.lco`](letter/sender.lco.md)       | Sender details printed on every new letter: name, address, phone, mail, place and signature. |
| [`skeleton.tex`](letter/skeleton.tex.md)   | Starting document of a new German business letter: recipient, subject, greeting, text and closing. |
| [`template.toml`](letter/template.toml.md) | Registers the letter as a template: its name in the app and the design and sender files a new letter gets. |
