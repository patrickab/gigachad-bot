# `packages/machine-settings/src`

Source of the machine settings reader, its scarcity rule, the limits of agents' browsers and a bun test preload.

`entries.ts` declares every entry with its rule and its value without the file. `reader.ts` finds and reads the file at each call, refuses it whole when anything is wrong, and fills in what it leaves out. `scarcity.ts` compares the machine's load and free memory with two of those settings to say whether the machine is scarce, the time to end what nobody uses. `index.ts` offers settings and scarcity to TypeScript callers, `command.ts` prints them for the shell and exits 2 on a refusal. Two files are unrelated to the settings: `browser-scope.ts` names the systemd slice of agents' browsers and the limits of one browser, for genai-host and the agent factory, and `test-run-folder.ts` gives each `bun test` run its own temp folder and lies here so that every factory release holds it.

## Parent

- [`packages/machine-settings/`](../machine-settings.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`browser-scope.ts`](src/browser-scope.ts.md)     | Defines the systemd slice and CPU limit under which agents' browsers run, shared by genai-host and the agent factory. |
| [`command.ts`](src/command.ts.md)                 | The command shell and Python callers use to read this machine's settings and whether it is scarce. |
| [`entries.ts`](src/entries.ts.md)                 | Declares every setting of the machine file: what it accepts and its value when the file leaves it out. |
| [`index.ts`](src/index.ts.md)                     | Public import of the machine settings: their values and sources, the refused-file error and the scarcity check. |
| [`reader.ts`](src/reader.ts.md)                   | Reads this machine's settings file and gives every setting its effective value and where it came from. |
| [`scarcity.ts`](src/scarcity.ts.md)               | The one rule for when this machine is scarce of CPU or memory, so that unused things get ended. |
| [`test-run-folder.ts`](src/test-run-folder.ts.md) | Preload of `bun test` that gives each run its own temp folder and removes it with the processes left behind. |

## Entry points

- [`packages/machine-settings/src/index.ts`](src/index.ts.md) — TypeScript import of this machine's settings
