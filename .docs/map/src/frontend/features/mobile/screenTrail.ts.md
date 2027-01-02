# `src/frontend/features/mobile/screenTrail.ts`

Tracks which phone screens were walked through, so Back returns to the previous one.

Consumes:
- The router and the browser's history

Provides:
- Tells whether Back has a phone screen to return to
- Replacing navigation and address rewrites that keep the trail in step

Invariants:
- Every replacing navigation between phone screens goes through here, else the trail drifts from the history

State:
- The trail of addresses, in module memory, empty after a page load

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imported by

- [`src/frontend/features/mobile/MobileScreen.tsx`](MobileScreen.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](new/NewSession.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](thread/ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/thread/shown.tsx`](thread/shown.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchTabs.tsx`](workbench/WorkbenchTabs.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`dropQueryParam`](#interface-dropQueryParam) | function | ×2 | ×2 | So that a reload does not apply the param again. | `src/frontend/features/mobile/screenTrail.ts:40-46` |
| [`replaceScreen`](#interface-replaceScreen) | function | ×2 | ×3 |  | `src/frontend/features/mobile/screenTrail.ts:19-22` |
| [`useReplaceScreen`](#interface-useReplaceScreen) | function | ×2 | ×4 | `replaceScreen` that does nothing once the calling screen was left: the user is elsewhere then. | `src/frontend/features/mobile/screenTrail.ts:25-33` |
| [`hasScreenBefore`](#interface-hasScreenBefore) | constant | ×1 | ×1 |  | `src/frontend/features/mobile/screenTrail.ts:17` |
| [`noteRewrittenAddress`](#interface-noteRewrittenAddress) | function | ×1 | ×1 |  | `src/frontend/features/mobile/screenTrail.ts:35-37` |
| [`noteScreen`](#interface-noteScreen) | function | ×1 | ×1 | Coming back to the screen before drops the one left. | `src/frontend/features/mobile/screenTrail.ts:11-15` |

<a id="interface-dropQueryParam"></a>

**`dropQueryParam`** · `src/frontend/features/mobile/screenTrail.ts:40-46` · function · ×2 files · ×2 uses

```ts
export function dropQueryParam(name: string)
```

So that a reload does not apply the param again.

<a id="interface-replaceScreen"></a>

**`replaceScreen`** · `src/frontend/features/mobile/screenTrail.ts:19-22` · function · ×2 files · ×3 uses

```ts
export function replaceScreen(router: ReplacingRouter, href: string)
```

<a id="interface-useReplaceScreen"></a>

**`useReplaceScreen`** · `src/frontend/features/mobile/screenTrail.ts:25-33` · function · ×2 files · ×4 uses

```ts
export function useReplaceScreen(): (href: string) => void
```

`replaceScreen` that does nothing once the calling screen was left: the user is elsewhere then.

<a id="interface-hasScreenBefore"></a>

**`hasScreenBefore`** · `src/frontend/features/mobile/screenTrail.ts:17` · constant · ×1 files · ×1 uses

```ts
export const hasScreenBefore
```

<a id="interface-noteRewrittenAddress"></a>

**`noteRewrittenAddress`** · `src/frontend/features/mobile/screenTrail.ts:35-37` · function · ×1 files · ×1 uses

```ts
export function noteRewrittenAddress()
```

<a id="interface-noteScreen"></a>

**`noteScreen`** · `src/frontend/features/mobile/screenTrail.ts:11-15` · function · ×1 files · ×1 uses

```ts
export function noteScreen(address: string)
```

Coming back to the screen before drops the one left.
