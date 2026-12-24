# `packages/agent-factory/src/pi/scout-map-write.ts`

The Pi extension that gives a scout, the read-only exploring agent, its map and git tools and a guarded shell

Consumes:
- The agent tool table's `git`, `map_read` and `map_write`, the same tools a scout thread gets from the tool server

Provides:
- A scout's tools in Pi, with Pi's own shell refusing commands that write

Facts:
- Nothing imports it by name: the factory's first extension loads it through the module path in the scout's role row, so moving the file means changing that row

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/read-only-bash.ts`](read-only-bash.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/agent-factory/src/pi/scout-map-write.ts:12-15` |

<a id="interface-default"></a>

**`default`** · `packages/agent-factory/src/pi/scout-map-write.ts:12-15` · function · ×0 files · ×0 uses

```ts
export default function (pi: ExtensionAPI)
```
