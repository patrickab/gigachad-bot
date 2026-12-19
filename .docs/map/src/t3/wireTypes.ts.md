# `src/t3/wireTypes.ts`

The t3 fork's payload fields the adapter reads, declared by hand: only those fields, in their encoded JSON form. Source…

## Directory

- [`src/t3/`](../t3.md)

## Imported by

- [`src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/events.ts`](events.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/sessionListing.ts`](sessionListing.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/transcript.ts`](transcript.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`T3ThreadProjection`](#interface-T3ThreadProjection) | type | ×7 | ×10 | `orchestration.getThreadProjection` with `fields: ["runs"]`, and the snapshot of `subscribeThread`. | `src/t3/wireTypes.ts:40` |
| [`T3Run`](#interface-T3Run) | type | ×6 | ×20 |  | `src/t3/wireTypes.ts:17-23` |
| [`T3Thread`](#interface-T3Thread) | type | ×3 | ×5 |  | `src/t3/wireTypes.ts:25-37` |
| [`T3Provider`](#interface-T3Provider) | type | ×2 | ×2 | One entry of `server.getConfig`'s `providers`: a provider instance. | `src/t3/wireTypes.ts:62-68` |
| [`T3RunStatus`](#interface-T3RunStatus) | type | ×2 | ×5 |  | `src/t3/wireTypes.ts:5-15` |
| [`T3ThreadStreamItem`](#interface-T3ThreadStreamItem) | type | ×2 | ×4 | One value of the `orchestration.subscribeThread` stream; kinds the adapter does not read are left open. | `src/t3/wireTypes.ts:43-46` |
| [`T3Project`](#interface-T3Project) | type | ×1 | ×2 |  | `src/t3/wireTypes.ts:48` |
| [`T3ProviderModel`](#interface-T3ProviderModel) | type | ×1 | ×2 |  | `src/t3/wireTypes.ts:55-59` |
| [`T3ShellSnapshot`](#interface-T3ShellSnapshot) | type | ×1 | ×1 | `GET /api/orchestration/shell`, as far as the adapter reads it. | `src/t3/wireTypes.ts:51` |
| [`T3ModelOptionDescriptor`](#interface-T3ModelOptionDescriptor) | type | ×0 | ×0 |  | `src/t3/wireTypes.ts:53` |

<a id="interface-T3ThreadProjection"></a>

**`T3ThreadProjection`** · `src/t3/wireTypes.ts:40` · type · ×7 files · ×10 uses

```ts
export type T3ThreadProjection
```

`orchestration.getThreadProjection` with `fields: ["runs"]`, and the snapshot of `subscribeThread`.

<a id="interface-T3Run"></a>

**`T3Run`** · `src/t3/wireTypes.ts:17-23` · type · ×6 files · ×20 uses

```ts
export type T3Run
```

<a id="interface-T3Thread"></a>

**`T3Thread`** · `src/t3/wireTypes.ts:25-37` · type · ×3 files · ×5 uses

```ts
export type T3Thread
```

<a id="interface-T3Provider"></a>

**`T3Provider`** · `src/t3/wireTypes.ts:62-68` · type · ×2 files · ×2 uses

```ts
export type T3Provider
```

One entry of `server.getConfig`'s `providers`: a provider instance.

<a id="interface-T3RunStatus"></a>

**`T3RunStatus`** · `src/t3/wireTypes.ts:5-15` · type · ×2 files · ×5 uses

```ts
export type T3RunStatus
```

<a id="interface-T3ThreadStreamItem"></a>

**`T3ThreadStreamItem`** · `src/t3/wireTypes.ts:43-46` · type · ×2 files · ×4 uses

```ts
export type T3ThreadStreamItem
```

One value of the `orchestration.subscribeThread` stream; kinds the adapter does not read are left open.

<a id="interface-T3Project"></a>

**`T3Project`** · `src/t3/wireTypes.ts:48` · type · ×1 files · ×2 uses

```ts
export type T3Project
```

<a id="interface-T3ProviderModel"></a>

**`T3ProviderModel`** · `src/t3/wireTypes.ts:55-59` · type · ×1 files · ×2 uses

```ts
export type T3ProviderModel
```

<a id="interface-T3ShellSnapshot"></a>

**`T3ShellSnapshot`** · `src/t3/wireTypes.ts:51` · type · ×1 files · ×1 uses

```ts
export type T3ShellSnapshot
```

`GET /api/orchestration/shell`, as far as the adapter reads it.

<a id="interface-T3ModelOptionDescriptor"></a>

**`T3ModelOptionDescriptor`** · `src/t3/wireTypes.ts:53` · type · ×0 files · ×0 uses

```ts
export type T3ModelOptionDescriptor
```
