# `templates/workbench/pdf.md`

Instructions for the agent that answers questions about a PDF from its extracted text.

Consumes:
- A first message with `File: <path>` for the PDF and `Text: <path>` for the text extracted from it

Provides:
- The prompt of the workbench role for PDFs

Invariants:
- The text file must exist and be named in the first message: the prompt tells the agent that it cannot read the PDF itself

Facts:
- The prompt forbids changing the PDF or its text file, though the role has tools that write

## Directory

- [`templates/workbench/`](../workbench.md)
