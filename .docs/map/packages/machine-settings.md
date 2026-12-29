# `packages/machine-settings`

Package that answers what differs per machine, such as its core limits, and whether it is short of CPU or memory.

It gives programs in different languages the same answer: TypeScript code imports it, and the command `scripts/machine-settings.sh` prints its answers for shell and any other caller. Every setting of the one optional file has a fallback, a fixed default or one derived from the hardware, so a machine without the file works; only the tailnet (the private network the machine is reached through) stays unset.

Each call reads the file again and checks it against the one declaration of the entries. A file with any fault is refused whole, with a message that names the file and the entry. The package also holds the one rule for when a machine is scarce: more load than its cores, or less free memory than the setting at which unused apps are stopped. Apart from the settings, it names the systemd slice of agents' browsers and the limits of one browser, which genai-host and the agent factory share.

## Boundaries

- No runtime dependency: the command must run with bun alone, before any packages are installed
- Does not import the app, the agent factory or Pi

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`src/`](machine-settings/src.md)                    | Source of the machine settings reader, its scarcity rule, the limits of agents' browsers and a bun test preload. |
| [`README.md`](machine-settings/README.md.md)         | Documents the per-machine settings file: every entry with its default, the shell command and the TypeScript use. |
| [`bunfig.toml`](machine-settings/bunfig.toml.md)     | Makes this package's `bun test` runs use a temp folder of their own, removed with the run. |
| [`package.json`](machine-settings/package.json.md)   | Manifest of the machine-settings package: what others may import from it and how it is type-checked and tested. |
| [`tsconfig.json`](machine-settings/tsconfig.json.md) | TypeScript type-check settings of the machine-settings package. |
