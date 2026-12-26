---
name: gigachad-latex
description: How the user wants LaTeX written, above all presentations, and where the templates are. Read it before you create or change a .tex file.
---

# Writing LaTeX

## Start

- When the user names an example, read it first and copy how it is built: theme, preamble, macros, folder layout, tone. It wins over every rule below
- Without one, look at the newest document of the same kind in that folder. Only when there is none, start from a template set: `../../templates/latex/<set>/skeleton.tex`, seen from this file. `draft` is the plain deck, `presentation` the designed one, `letter` a DIN 5008 letter
- A new document gets its own folder with `main.tex`, the files its theme needs (`files` in the set's `template.toml`) and `imgs/` for images. Reference images relative to that folder, never with `\graphicspath`
- Every other `.tex` file starts with `% !TEX root = <relative path to the root>`
- When the root says `\usetheme{X}` and the template set `X` has a `STYLE.md`, read it: it explains the theme's macros

## Slides

- One message per slide. A slide that needs two is two slides
- The titles read in order tell the talk
- A title names the topic in a few plain words. A subtitle is optional and adds the finding or the scope. If it sounds unnatural when spoken, rewrite it
- Show rather than describe: where a figure, number or equation carries the evidence, it gets the space and the text stays short
- Structure comes from `\section` and `\subsection`; the theme draws agenda and chapter slides from them
- Speaker notes only when the user asks for them

## Content

- Never invent: no results, numbers, references or citation keys that are not in the project or given by the user. Say what is missing
- Whatever is taken from elsewhere names its source right where it is used

## Editing

- Small edits in place. Keep the author's voice, macros, labels and every line you were not asked to change
- Ask before you delete text or files
- The user edits the same files: read a file again before you change it

## Building

- Where the app shows the document beside the chat, it rebuilds the PDF on every change: do not build it yourself
- Otherwise build once when you are done, with `latexmk -pdf -interaction=nonstopmode -outdir=<a temporary folder> main.tex` in the document's folder, and fix what fails. Leave no build files in the project
