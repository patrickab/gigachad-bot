# `factory`

?

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                  | Description |
| ------------------------------------- | --- |
| [`gates.sh`](factory/gates.sh.md)     | The repository's one check pipeline: lint, types, tests and build checks, for developers and the agent factory. |
| [`preview.sh`](factory/preview.sh.md) | Starts and stops the running copy of the app that the factory's final review checks for a wave of tasks. |

## Entry points

- [`factory/gates.sh`](factory/gates.sh.md) — Checks and tests, run by hand and by the factory
- [`factory/preview.sh`](factory/preview.sh.md) — Review preview of a wave, called by the factory
