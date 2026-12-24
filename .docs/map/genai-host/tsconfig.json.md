# `genai-host/tsconfig.json`

TypeScript settings for type-checking genai-host's source, tests and Pi extensions; nothing is compiled.

Consumes:
- Bun's type definitions

Provides:
- The strict type check that the check pipeline runs in genai-host
- The base settings that `pi-extensions/tsconfig.json` extends

Invariants:
- A project that extends this file sets its own build info path; an inherited one makes both overwrite the same file

State:
- The last check's result in the root's `node_modules/.cache/genai-host.tsbuildinfo`, from which the next check starts

Facts:
- Imports name files with their .ts ending, which is allowed only because nothing is emitted: bun runs the source directly

## Directory

- [`genai-host/`](../genai-host.md)
