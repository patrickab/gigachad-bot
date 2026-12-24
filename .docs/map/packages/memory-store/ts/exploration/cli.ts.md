# `packages/memory-store/ts/exploration/cli.ts`

The command line of the exploration plugin, reached as `memory-store exploration ...` through `ts/cli/main.ts`.

## Directory

- [`packages/memory-store/ts/exploration/`](../exploration.md)

## Imports

- [`packages/memory-store/ts/exploration/index.ts`](index.ts.md)
- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)

## Imported by

- [`packages/memory-store/ts/cli/main.ts`](../cli/main.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EXPLORATION_OPTIONS`](#interface-EXPLORATION_OPTIONS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/exploration/cli.ts:28-37` |
| [`runExplorationCli`](#interface-runExplorationCli) | function | ×1 | ×1 | One invocation: `argv` as `memory-store` got it, its first positional `exploration`. | `packages/memory-store/ts/exploration/cli.ts:138-149` |

<a id="interface-EXPLORATION_OPTIONS"></a>

**`EXPLORATION_OPTIONS`** · `packages/memory-store/ts/exploration/cli.ts:28-37` · constant · ×1 files · ×1 uses

```ts
export const EXPLORATION_OPTIONS
```

<a id="interface-runExplorationCli"></a>

**`runExplorationCli`** · `packages/memory-store/ts/exploration/cli.ts:138-149` · function · ×1 files · ×1 uses

```ts
export async function runExplorationCli(argv: readonly string[], readStdin: () => Promise<string>): Promise<Output>
```

One invocation: `argv` as `memory-store` got it, its first positional `exploration`.
