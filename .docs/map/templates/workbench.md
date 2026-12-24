# `templates/workbench`

Instructions for the AI agents that work beside an open document in the app, one prompt per document type.

The workbench is the app's view that shows a document next to an agent chat. Each prompt tells its agent what it may do with that type: the LaTeX, Markdown and notebook agents edit the files, while the PDF and canvas agents only answer questions, from the PDF's extracted text or from screenshots the user sends.

A session starts with a first message from the app that names the document, and the prompt explains how to read it. For LaTeX, Markdown and notebooks, a selection arrives as a file and line range with the quoted lines. The user edits LaTeX and Markdown files in Neovim at the same time, so those agents must read a file again before each edit. The LaTeX agent never compiles, because the PDF rebuilds on a file change, and the notebook agent never runs code, because the user runs the cells in the browser.

## Boundaries

- The formats of the first message and of a selection described here must match what the app sends
- The LaTeX prompt relies on the style guides, skeletons and `template.toml` files of the sets in `templates/latex`

## Where to change

- Change slide rules that apply to every LaTeX theme, or how a deck moves from the draft to the presentation theme: `templates/workbench/latex.md`
- Change how agents handle Mermaid diagram or mind map documents: `templates/workbench/markdown.md`

## Parent

- [`templates/`](../templates.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`canvas.md`](workbench/canvas.md.md)     | Instructions for the agent that answers questions about a whiteboard canvas beside it. |
| [`latex.md`](workbench/latex.md.md)       | Instructions for the agent that edits a LaTeX project beside its live PDF: papers, slide decks and letters. |
| [`markdown.md`](workbench/markdown.md.md) | Instructions for the agent that edits a Markdown document, Mermaid diagram or mind map beside it. |
| [`notebook.md`](workbench/notebook.md.md) | Instructions for the agent that edits a Jupyter notebook while the user runs it in the browser. |
| [`pdf.md`](workbench/pdf.md.md)           | Instructions for the agent that answers questions about a PDF from its extracted text. |
