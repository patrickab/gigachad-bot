# `templates/workbench/pdf.md`

Instructions for the agent that answers questions about a PDF from its extracted text.

Consumes:
- A first message with `File: <path>` for the PDF and `Text: <path>` for the text extracted from it

Provides:
- The prompt of the workbench role for PDFs

Invariants:
- The text file must exist and be named in the first message: the agent cannot read the PDF itself

Facts:
- The agent only reads: neither the PDF nor its text file may be changed

## Directory

- [`templates/workbench/`](../workbench.md)
