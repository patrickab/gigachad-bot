# `packages/machine-settings/src`

Source of the machine settings reader and its command, plus the temp-folder preload of the repository's bun tests.

`entries.ts` declares every entry with its rule and its value without the file. `reader.ts` finds and reads the file at each call, refuses it whole when anything is wrong, and fills in what it leaves out. `index.ts` offers the result to TypeScript callers, `command.ts` prints it for the shell and exits 2 on a refusal. `test-run-folder.ts` is unrelated to the settings: it gives each `bun test` run its own temp folder, and lies here so that every factory release holds it.

## Parent

- [`packages/machine-settings/`](../machine-settings.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`command.ts`](src/command.ts.md)                 | The command shell and Python callers use to read this machine's settings and whether it is scarce. |
| [`entries.ts`](src/entries.ts.md)                 | Declares every setting of the machine file: what it accepts and its value when the file leaves it out. |
| [`index.ts`](src/index.ts.md)                     | What TypeScript callers get of this machine's settings: the values, their sources and the error of a refused file.… |
| [`reader.ts`](src/reader.ts.md)                   | Reads the machine file and answers every entry's effective value and source. |
| [`test-run-folder.ts`](src/test-run-folder.ts.md) | Preload of `bun test` that gives each run its own temp folder and removes it with the processes left behind. |
