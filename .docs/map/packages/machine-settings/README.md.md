# `packages/machine-settings/README.md`

Documents the per-machine settings file: every entry with its default, the shell command and the TypeScript use.

The reference for anyone who reads or adds a value that differs from machine to machine. It also points to the two other things the package holds: the limits of agents' browsers and the temp folder of test runs.

Provides:
- The table of entries with accepted values, defaults and meanings
- The command's output forms and exit code, and when a machine counts as scarce of CPU or memory

Invariants:
- A new entry goes into `src/entries.ts` and into this file's entry table

Facts:
- An entry written without a value is invalid, and a `name` of digits alone needs quotes

## Directory

- [`packages/machine-settings/`](../machine-settings.md)
