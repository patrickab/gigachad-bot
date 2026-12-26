# `packages/machine-settings/src`

Source of the machine settings reader and its command, plus the temp-folder preload of the repository's bun tests.

`entries.ts` declares every entry with its rule and its value without the file. `reader.ts` finds and reads the file at each call, refuses it whole when anything is wrong, and fills in what it leaves out. `index.ts` offers the result to TypeScript callers, `command.ts` prints it for the shell and exits 2 on a refusal. `test-run-folder.ts` is unrelated to the settings: it gives each `bun test` run its own temp folder, and lies here so that every factory release holds it.

## Parent

- [`packages/machine-settings/`](../machine-settings.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`command.ts`](src/command.ts.md)                 | The command behind `scripts/machine-settings.sh`: prints this machine's effective settings. |
| [`entries.ts`](src/entries.ts.md)                 | The one declaration of the machine file's entries: what each accepts and what it is when the file leaves it out. |
| [`index.ts`](src/index.ts.md)                     | What TypeScript callers get of this machine's settings: the values, their sources and the error of a refused file.… |
| [`reader.ts`](src/reader.ts.md)                   | Reads the machine file and answers every entry's effective value and source. |
| [`test-run-folder.ts`](src/test-run-folder.ts.md) | Preload of every `bun test` run (the `bunfig.toml` of each folder with bun tests, and the root's): the run gets a… |
