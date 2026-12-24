# `packages/completion-bridge/tsconfig.json`

TypeScript settings for type-checking the completion-bridge package and its tests.

Consumes:
- Bun's type definitions, the only type package it names; the ambient types of `src/pi/pi-usage-meters.d.ts` come in with `src`

Provides:
- A strict type check of `src` and `test` that emits no JavaScript

State:
- The last check's result in the root's `node_modules/.cache/completion-bridge.tsbuildinfo`, from which the next check starts

## Directory

- [`packages/completion-bridge/`](../completion-bridge.md)
