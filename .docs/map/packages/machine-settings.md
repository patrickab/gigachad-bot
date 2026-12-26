# `packages/machine-settings`

Package that answers what differs per machine, such as its name and core limits, from one optional settings file.

It gives programs in different languages the same answer: TypeScript code imports it, and the command `scripts/machine-settings.sh` prints its values for shell and any other caller. Every value has a fallback, a fixed default or one derived from the hardware, so a machine without the file works; only the tailnet (the private network the machine is reached through) stays unset.

Each call reads the file again and checks it against the one declaration of the entries. A file with any fault is refused whole, with a message that names the file and the entry.

## Boundaries

- No runtime dependency: the command must run with bun alone, before any packages are installed
- Does not import the app, the agent factory or Pi

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`src/`](machine-settings/src.md)                    | Source of the machine settings reader: the declared entries, the file's check and the command that prints them. |
| [`README.md`](machine-settings/README.md.md)         | ? |
| [`bunfig.toml`](machine-settings/bunfig.toml.md)     | A temp folder of the run's own, removed with it. |
| [`package.json`](machine-settings/package.json.md)   | ? |
| [`tsconfig.json`](machine-settings/tsconfig.json.md) | ? |
