# `pi-host/src/engine/engineChoice.ts`

The agent engine pi-host serves, chosen once at start from `GIGACHAD_ENGINE` (contract engine-choice, "The setting").

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/engine/index.ts`](index.ts.md)
- [`pi-host/src/engine/piThreads.ts`](piThreads.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`chooseEngine`](#interface-chooseEngine) | function | ×1 | ×1 | The engine `setting` names, with its state files in `stateDirectory`. | `pi-host/src/engine/engineChoice.ts:40-47` |
| [`EngineChoice`](#interface-EngineChoice) | type | ×0 | ×0 |  | `pi-host/src/engine/engineChoice.ts:29-35` |
| [`EngineConnectors`](#interface-EngineConnectors) | type | ×0 | ×0 |  | `pi-host/src/engine/engineChoice.ts:27` |
| [`EngineKind`](#interface-EngineKind) | type | ×0 | ×0 |  | `pi-host/src/engine/engineChoice.ts:19` |

<a id="interface-chooseEngine"></a>

**`chooseEngine`** · `pi-host/src/engine/engineChoice.ts:40-47` · function · ×1 files · ×1 uses

```ts
export function chooseEngine(setting: string | undefined, stateDirectory: string, connectors: EngineConnectors = DEFAULT_CONNECTORS): EngineChoice
```

The engine `setting` names, with its state files in `stateDirectory`.

<a id="interface-EngineChoice"></a>

**`EngineChoice`** · `pi-host/src/engine/engineChoice.ts:29-35` · type · ×0 files · ×0 uses

```ts
export type EngineChoice
```

<a id="interface-EngineConnectors"></a>

**`EngineConnectors`** · `pi-host/src/engine/engineChoice.ts:27` · type · ×0 files · ×0 uses

```ts
export type EngineConnectors
```

<a id="interface-EngineKind"></a>

**`EngineKind`** · `pi-host/src/engine/engineChoice.ts:19` · type · ×0 files · ×0 uses

```ts
export type EngineKind
```
