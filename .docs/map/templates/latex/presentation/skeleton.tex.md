# `templates/latex/presentation/skeleton.tex`

Starting document of a new polished slide deck: title, agenda, two placeholder chapters and a closing sentence.

It becomes the main file of a new presentation. The generated example deck uses the same title, agenda and closing slides, so those have no pattern file of their own.

Consumes:
- The presentation theme beside it, loaded with the chapter progress bar

Provides:
- The frame around the example deck: the build script replaces its chapters by the slide patterns

Invariants:
- The first line is a comment, chapters start with `\section` at the start of a line, and the closing slide is the last frame: the build script cuts the text there

## Directory

- [`templates/latex/presentation/`](../presentation.md)
