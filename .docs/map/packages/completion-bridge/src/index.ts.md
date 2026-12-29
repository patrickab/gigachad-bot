# `packages/completion-bridge/src/index.ts`

Main entry of completion-bridge: passes on the engine-neutral contract of chat completions and nothing else.
Entry: Package entry `completion-bridge`: the contract

The adapter over Pi and the shared test suite lie behind entries of their own, so importing this one loads no Pi code.

Provides:
- The contract's types, the error class and the list of reset results

Invariants:
- No Pi code is imported here

## Directory

- [`packages/completion-bridge/src/`](../src.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](contract.ts.md)
