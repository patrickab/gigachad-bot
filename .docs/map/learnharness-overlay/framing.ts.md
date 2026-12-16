# `learnharness-overlay/framing.ts`

?

## Directory

- [`learnharness-overlay/`](../learnharness-overlay.md)

## Imported by

- [`learnharness-overlay/next.config.ts`](next.config.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`frameAncestorOrigins`](#interface-frameAncestorOrigins) | function | ×1 | ×1 | Origins from `GIGACHAD_LEARNHARNESS_FRAME_ANCESTORS`, an invalid entry throws (the build fails naming it). | `learnharness-overlay/framing.ts:8-13` |
| [`withFraming`](#interface-withFraming) | function | ×1 | ×1 | Only the shell's origins may frame LearnHarness, and only they reach its bridge. | `learnharness-overlay/framing.ts:22-35` |
| [`FRAME_ANCESTORS_ENV`](#interface-FRAME_ANCESTORS_ENV) | constant | ×0 | ×0 | Shell origins allowed to frame LearnHarness and drive its bridge, space or comma separated (run-learnharness.sh sets… | `learnharness-overlay/framing.ts:4` |

<a id="interface-frameAncestorOrigins"></a>

**`frameAncestorOrigins`** · `learnharness-overlay/framing.ts:8-13` · function · ×1 files · ×1 uses

```ts
export function frameAncestorOrigins(rawValue = process.env[FRAME_ANCESTORS_ENV] ?? ""): string[]
```

Origins from `GIGACHAD_LEARNHARNESS_FRAME_ANCESTORS`, an invalid entry throws (the build fails naming it).

<a id="interface-withFraming"></a>

**`withFraming`** · `learnharness-overlay/framing.ts:22-35` · function · ×1 files · ×1 uses

```ts
export function withFraming(config: NextConfig, origins: string[]): NextConfig
```

Only the shell's origins may frame LearnHarness, and only they reach its bridge.

- CSP `frame-ancestors 'self' <origins>` on every page (upstream sends none), 'self' keeps LearnHarness's own frames
- The origins reach the browser bundle as `process.env.GIGACHAD_LEARNHARNESS_FRAME_ANCESTORS` (`embed/bridge.tsx`)
- Both are fixed at build time, the launcher rebuilds when the list changes

<a id="interface-FRAME_ANCESTORS_ENV"></a>

**`FRAME_ANCESTORS_ENV`** · `learnharness-overlay/framing.ts:4` · constant · ×0 files · ×0 uses

```ts
export const FRAME_ANCESTORS_ENV
```

Shell origins allowed to frame LearnHarness and drive its bridge, space or comma separated (run-learnharness.sh sets it).
