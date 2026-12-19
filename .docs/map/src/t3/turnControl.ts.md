# `src/t3/turnControl.ts`

Turn control on the t3 fork: starting a turn with its delivery (`send`, `steer`, `queue`) and `interrupt`.

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/turnControl.ts:26` |
| [`interrupt`](#interface-interrupt) | function | ×0 | ×0 |  | `src/t3/turnControl.ts:68-83` |
| [`send`](#interface-send) | function | ×0 | ×0 |  | `src/t3/turnControl.ts:37-66` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/turnControl.ts:26` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-interrupt"></a>

**`interrupt`** · `src/t3/turnControl.ts:68-83` · function · ×0 files · ×0 uses

```ts
export async function interrupt(wire: Wire, id: SessionId): Promise<void>
```

<a id="interface-send"></a>

**`send`** · `src/t3/turnControl.ts:37-66` · function · ×0 files · ×0 uses

```ts
export async function send(wire: Wire, id: SessionId, input: SendInput): Promise<TurnId>
```
