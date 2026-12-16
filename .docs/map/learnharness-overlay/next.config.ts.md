# `learnharness-overlay/next.config.ts`

?

## Directory

- [`learnharness-overlay/`](../learnharness-overlay.md)

## Imports

- [`learnharness-overlay/framing.ts`](framing.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PROJECT_ROOT`](#interface-PROJECT_ROOT) | constant | ×0 | ×0 | The upstream worktree this file lands in as custom/next.config.ts, wherever the build runs from. | `learnharness-overlay/next.config.ts:8` |
| [`listOverriddenModules`](#interface-listOverriddenModules) | function | ×0 | ×0 | Upstream module paths (e.g. `components/model-picker`) that a file under custom/overrides replaces. The directory is… | `learnharness-overlay/next.config.ts:17-23` |
| [`overrideAliases`](#interface-overrideAliases) | function | ×0 | ×0 | Turbopack aliases requests, not files: cover the `@/` import, also with the `.tsx`/`.ts` suffix LearnHarness writes on… | `learnharness-overlay/next.config.ts:34-42` |
| [`withCustom`](#interface-withCustom) | function | ×0 | ×0 | Apply the overlay to upstream's Next config. | `learnharness-overlay/next.config.ts:53-65` |

<a id="interface-PROJECT_ROOT"></a>

**`PROJECT_ROOT`** · `learnharness-overlay/next.config.ts:8` · constant · ×0 files · ×0 uses

```ts
export const PROJECT_ROOT
```

The upstream worktree this file lands in as custom/next.config.ts, wherever the build runs from.

<a id="interface-listOverriddenModules"></a>

**`listOverriddenModules`** · `learnharness-overlay/next.config.ts:17-23` · function · ×0 files · ×0 uses

```ts
export function listOverriddenModules(projectRoot: string): string[]
```

Upstream module paths (e.g. `components/model-picker`) that a file under custom/overrides replaces.
The directory is optional: without it nothing is replaced.

<a id="interface-overrideAliases"></a>

**`overrideAliases`** · `learnharness-overlay/next.config.ts:34-42` · function · ×0 files · ×0 uses

```ts
export function overrideAliases(upstreamModules: string[]): Record<string, string>
```

Turbopack aliases requests, not files: cover the `@/` import, also with the `.tsx`/`.ts` suffix LearnHarness writes on
many imports (`@/components/settings/settings-dialog.tsx`), and a sibling's bare `./X` import.

- Never a suffixed `./X.tsx`/`./X.ts` key: Turbopack lets those capture `./<dir>/X` too, so an overlay module
  `./embed/X` (and `@/custom/embed/X`) would resolve to the override of `X`. No upstream sibling import of an
  overridden module carries a suffix
- Any other request (e.g. the replacement's `../../../components/X`) reaches the upstream file, so a replacement can wrap it

<a id="interface-withCustom"></a>

**`withCustom`** · `learnharness-overlay/next.config.ts:53-65` · function · ×0 files · ×0 uses

```ts
export function withCustom(upstreamConfig: NextConfig, projectRoot = PROJECT_ROOT, origins = frameAncestorOrigins()): NextConfig
```

Apply the overlay to upstream's Next config.

- Every file under `custom/overrides` replaces the upstream module at the same path
- Only `GIGACHAD_LEARNHARNESS_FRAME_ANCESTORS` may frame the app and talk to its bridge (`./framing`)
- Object in, object out: upstream's own tests read the default export of `next.config.ts` as a `NextConfig`
- Turbopack only, LearnHarness builds and serves with it (`next build`, `next dev`)
- A replacement wraps upstream by importing it by a relative path (`../../../components/X`), never `@/` or `./X`
