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
- [`src/frontend/features/mobile/workbench/WorkbenchTabs.tsx`](workbench/WorkbenchTabs.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`dropQueryParam`](#interface-dropQueryParam) | function | ×2 | ×2 | Take `name` out of the shown screen's address, so a reload does not apply it again. | `src/frontend/features/mobile/screenTrail.ts:42-48` |
| [`replaceScreen`](#interface-replaceScreen) | function | ×2 | ×3 | Show `href` in the place of the current screen. Every replacing navigation between phone screens goes through here. | `src/frontend/features/mobile/screenTrail.ts:20-23` |
| [`hasScreenBefore`](#interface-hasScreenBefore) | constant | ×1 | ×1 |  | `src/frontend/features/mobile/screenTrail.ts:17` |
| [`noteRewrittenAddress`](#interface-noteRewrittenAddress) | function | ×1 | ×1 | Note that the shown screen's address was rewritten in place. | `src/frontend/features/mobile/screenTrail.ts:37-39` |
| [`noteScreen`](#interface-noteScreen) | function | ×1 | ×1 | Note the shown screen's address; coming back to the one before drops the left one. | `src/frontend/features/mobile/screenTrail.ts:11-15` |
| [`useReplaceScreen`](#interface-useReplaceScreen) | function | ×1 | ×3 | `replaceScreen` for what a screen starts: does nothing once that screen was left, the user is elsewhere then. | `src/frontend/features/mobile/screenTrail.ts:26-34` |

<a id="interface-dropQueryParam"></a>

**`dropQueryParam`** · `src/frontend/features/mobile/screenTrail.ts:42-48` · function · ×2 files · ×2 uses

```ts
export function dropQueryParam(name: string)
```

Take `name` out of the shown screen's address, so a reload does not apply it again.

<a id="interface-replaceScreen"></a>

**`replaceScreen`** · `src/frontend/features/mobile/screenTrail.ts:20-23` · function · ×2 files · ×3 uses

```ts
export function replaceScreen(router: ReplacingRouter, href: string)
```

Show `href` in the place of the current screen. Every replacing navigation between phone screens goes through here.

<a id="interface-hasScreenBefore"></a>

**`hasScreenBefore`** · `src/frontend/features/mobile/screenTrail.ts:17` · constant · ×1 files · ×1 uses

```ts
export const hasScreenBefore
```

<a id="interface-noteRewrittenAddress"></a>

**`noteRewrittenAddress`** · `src/frontend/features/mobile/screenTrail.ts:37-39` · function · ×1 files · ×1 uses

```ts
export function noteRewrittenAddress()
```

Note that the shown screen's address was rewritten in place.

<a id="interface-noteScreen"></a>

**`noteScreen`** · `src/frontend/features/mobile/screenTrail.ts:11-15` · function · ×1 files · ×1 uses

```ts
export function noteScreen(address: string)
```

Note the shown screen's address; coming back to the one before drops the left one.

<a id="interface-useReplaceScreen"></a>

**`useReplaceScreen`** · `src/frontend/features/mobile/screenTrail.ts:26-34` · function · ×1 files · ×3 uses

```ts
export function useReplaceScreen(): (href: string) => void
```

`replaceScreen` for what a screen starts: does nothing once that screen was left, the user is elsewhere then.
