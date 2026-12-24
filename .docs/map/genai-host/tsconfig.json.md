# `genai-host/tsconfig.json`

TypeScript settings for type-checking genai-host's source, tests and Pi extensions; nothing is compiled.

Consumes:
- Bun's type definitions

Provides:
- The strict type check that the check pipeline runs in genai-host

Facts:
- Imports name files with their .ts ending, which is allowed only because nothing is emitted: bun runs the source directly

## Directory

- [`genai-host/`](../genai-host.md)
