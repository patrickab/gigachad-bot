# `skills/gigachad-latex/SKILL.md`

Skill that tells agents how the user wants LaTeX written, above all presentations.
Entry: Skill `gigachad-latex`, read before writing a .tex file

Coding threads list it as a skill and the chat of a LaTeX project gets it as a context file.

Consumes:
- The template sets under `templates/latex/`, their `template.toml` and, where present, `STYLE.md`

Provides:
- The user's rules on starting a document, slides, invented content, editing and building

Invariants:
- The template path is relative to this file: moving it or the templates breaks the reference

Facts:
- An example the user names wins over every rule
- Where the app shows the document beside the chat it rebuilds the PDF itself: the agent does not build

## Directory

- [`skills/gigachad-latex/`](../gigachad-latex.md)
