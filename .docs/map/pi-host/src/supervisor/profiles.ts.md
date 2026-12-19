# `pi-host/src/supervisor/profiles.ts`

Maps session profiles (coding, document, sandboxed) to Pi CLI arguments.

Consumes:
- POST /sessions profile fields

Provides:
- parseProfileSpec
- profileArgs: document adds --append-system-prompt, optional --tools allowlist with --no-skills/--no-extensions/--no-prompt-templates/--no-approve

## Directory

- [`pi-host/src/supervisor/`](../supervisor.md)

## Imports

- [`pi-host/src/host/index.ts`](../host/index.ts.md)

## Imported by

- [`pi-host/src/supervisor/host.ts`](host.ts.md)
- [`pi-host/src/supervisor/resume.ts`](resume.ts.md)
- [`pi-host/src/supervisor/session.ts`](session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProfileSpec`](#interface-ProfileSpec) | type | ×3 | ×6 |  | `pi-host/src/supervisor/profiles.ts:17-19` |
| [`ModelRef`](#interface-ModelRef) | type | ×1 | ×1 |  | `pi-host/src/supervisor/profiles.ts:21` |
| [`childModels`](#interface-childModels) | function | ×1 | ×1 | The models a child of `spec` tries, in order, for a requested `&lt;provider>/&lt;id>`: sandboxed children reach it only as… | `pi-host/src/supervisor/profiles.ts:69-73` |
| [`parseProfileSpec`](#interface-parseProfileSpec) | function | ×1 | ×1 | The profile fields of a `POST /sessions` body as a spec, or the 400 error code. | `pi-host/src/supervisor/profiles.ts:29-49` |
| [`profileArgs`](#interface-profileArgs) | function | ×1 | ×1 | Pi arguments a profile adds after `--mode rpc` (Pi 1.5.2 `cli.md`). | `pi-host/src/supervisor/profiles.ts:52-57` |
| [`sameProfile`](#interface-sameProfile) | function | ×1 | ×3 | True when a child started for `a` serves a request for `b`. | `pi-host/src/supervisor/profiles.ts:60-63` |

<a id="interface-ProfileSpec"></a>

**`ProfileSpec`** · `pi-host/src/supervisor/profiles.ts:17-19` · type · ×3 files · ×6 uses

```ts
export type ProfileSpec
```

<a id="interface-ModelRef"></a>

**`ModelRef`** · `pi-host/src/supervisor/profiles.ts:21` · type · ×1 files · ×1 uses

```ts
export type ModelRef
```

<a id="interface-childModels"></a>

**`childModels`** · `pi-host/src/supervisor/profiles.ts:69-73` · function · ×1 files · ×1 uses

```ts
export function childModels(spec: ProfileSpec, model: ModelRef): ModelRef[]
```

The models a child of `spec` tries, in order, for a requested `<provider>/<id>`: sandboxed children reach it only as
`gateway` (C2), local ones by its own provider when they have it, else through `gateway`.

<a id="interface-parseProfileSpec"></a>

**`parseProfileSpec`** · `pi-host/src/supervisor/profiles.ts:29-49` · function · ×1 files · ×1 uses

```ts
export function parseProfileSpec(fields: { profile: unknown; systemPrompt: unknown; tools: unknown }): ProfileSpec | { error: string }
```

The profile fields of a `POST /sessions` body as a spec, or the 400 error code.

<a id="interface-profileArgs"></a>

**`profileArgs`** · `pi-host/src/supervisor/profiles.ts:52-57` · function · ×1 files · ×1 uses

```ts
export function profileArgs(spec: ProfileSpec): string[]
```

Pi arguments a profile adds after `--mode rpc` (Pi 1.5.2 `cli.md`).

<a id="interface-sameProfile"></a>

**`sameProfile`** · `pi-host/src/supervisor/profiles.ts:60-63` · function · ×1 files · ×3 uses

```ts
export function sameProfile(a: ProfileSpec, b: ProfileSpec): boolean
```

True when a child started for `a` serves a request for `b`.
