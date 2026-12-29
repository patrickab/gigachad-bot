# `src/heavy_jobs`

The PDF parsing program, with a Python environment apart from the app's.

MinerU, which turns PDFs into Markdown, pins many packages; an environment and lockfile of their own keep those pins from holding the app's back. The backend runs the program as a process of its own, with the input as arguments, and reads what it wrote. The backend's launcher and the production deploy install the environment into this folder.

## Boundaries

- The program imports nothing of lib, backend or config, and the app never imports it
- No member of the root's uv workspace; worktrees of tasks, sessions and previews get no environment here and use the main checkout's

## Parent

- [`src/`](../src.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`.python-version`](heavy_jobs/.python-version.md) | Names Python 3.12 for the separate environment of the PDF parsing program. |
| [`parse_pdf.py`](heavy_jobs/parse_pdf.py.md)       | Parses one PDF with MinerU in the heavy jobs' own Python environment. |
| [`pyproject.toml`](heavy_jobs/pyproject.toml.md)   | Declares the separate Python environment of the PDF parsing program, so its pins never hold the app back. |
