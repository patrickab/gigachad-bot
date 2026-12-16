# `pi-host/src/host/local/holders.ts`

Holder markers: which session another Pi process holds (M28). Pi locks no session file, so every Pi that loads…

## Directory

- [`pi-host/src/host/local/`](../local.md)

## Imports

- [`pi-host/src/host/index.ts`](../index.ts.md)
- [`pi-host/src/host/local/paths.ts`](paths.ts.md)
- [`pi-host/src/json.ts`](../../json.ts.md)
- [`pi-host/src/supervisor/process-identity.ts`](../../supervisor/process-identity.ts.md)

## Imported by

- [`pi-host/src/host/local/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`endSessionHolder`](#interface-endSessionHolder) | function | ×1 | ×1 | Ends the Pi process that holds `sessionPath` (SIGTERM: Pi has persisted every entry already) and waits until it is… | `pi-host/src/host/local/holders.ts:40-54` |
| [`sessionHolder`](#interface-sessionHolder) | function | ×1 | ×1 | The live process another Pi holds `sessionPath` with, undefined when none does. Stale markers are removed. | `pi-host/src/host/local/holders.ts:31-34` |
| [`holdersDir`](#interface-holdersDir) | function | ×0 | ×0 | Directory of the holder markers, one `&lt;pid>.json` per Pi process. | `pi-host/src/host/local/holders.ts:26-28` |

<a id="interface-endSessionHolder"></a>

**`endSessionHolder`** · `pi-host/src/host/local/holders.ts:40-54` · function · ×1 files · ×1 uses

```ts
export async function endSessionHolder(sessionPath: string, timeoutMs: number): Promise<EndHolderOutcome>
```

Ends the Pi process that holds `sessionPath` (SIGTERM: Pi has persisted every entry already) and waits until it is
gone. Only an idle holder is ended: one in a turn, or whose marker does not say, stays.

<a id="interface-sessionHolder"></a>

**`sessionHolder`** · `pi-host/src/host/local/holders.ts:31-34` · function · ×1 files · ×1 uses

```ts
export async function sessionHolder(sessionPath: string): Promise<SessionHolder | undefined>
```

The live process another Pi holds `sessionPath` with, undefined when none does. Stale markers are removed.

<a id="interface-holdersDir"></a>

**`holdersDir`** · `pi-host/src/host/local/holders.ts:26-28` · function · ×0 files · ×0 uses

```ts
export function holdersDir(): string
```

Directory of the holder markers, one `<pid>.json` per Pi process.
