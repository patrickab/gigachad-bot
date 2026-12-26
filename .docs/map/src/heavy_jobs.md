# `src/heavy_jobs`

Programs for PDF parsing and deep research, with a Python environment apart from the app's.

MinerU, which turns PDFs into Markdown, and GPT-Researcher, which writes web research reports, pin many packages; an environment and lockfile of their own keep those pins from holding the app's back. Each program is made to run as a process: it takes its input as arguments or on standard input and leaves its result in a file. The backend's launcher and the production deploy install the environment into this folder.

## Boundaries

- The programs import nothing of lib, backend or config, and the app never imports them
- No member of the root's uv workspace; worktrees of tasks, sessions and previews get no environment here

## Parent

- [`src/`](../src.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`.python-version`](heavy_jobs/.python-version.md) | ? |
| [`parse_pdf.py`](heavy_jobs/parse_pdf.py.md)       | Parse one PDF with MinerU: takes the arguments of `mineru-kit parse`. |
| [`pyproject.toml`](heavy_jobs/pyproject.toml.md)   | The environment of the programs in this folder, apart from the app's, so that the pins of MinerU and GPT-Researcher… |
| [`research.py`](heavy_jobs/research.py.md)         | Run GPT-Researcher once: `research.py &lt;result file>`. |
