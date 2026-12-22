# `ts/cli`

Command-line front end of the memory store: parses arguments, runs one store call, prints the result.

Holds the `memory-store` CLI, the package's executable entry. It offers create, ls, read and apply commands over the store API so people and scripts can use memory stores without writing code. Its runner returns exit code and output instead of printing, so it can be tested; only the script block prints.

## Boundaries

- Depends only on the store API (ts/store) and shared ts/ code
- Nothing should depend on it; it is an entry point

## Parent

- [`ts/`](../ts.md)

## Contents

| Name                        | Description |
| --------------------------- | --- |
| [`main.ts`](cli/main.ts.md) | The `memory-store` command line: parses arguments, runs one store call and prints the result. |

## Entry points

- [`ts/cli/main.ts`](cli/main.ts.md) — The `memory-store` CLI (package bin, `bun ts/cli/main.ts`)

## Imports from

- [`ts/`](../ts.md)
- [`ts/store/`](store.md)
