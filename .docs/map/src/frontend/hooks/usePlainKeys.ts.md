# `src/frontend/hooks/usePlainKeys.ts`

Provides single-key shortcuts without modifiers that do not fire while the user types or a dialog is open.

Consumes:
- Whether the tab is in front, asked at each key press, and whether a key event's target belongs to the caller

Provides:
- Runs the caller's action for the lower-case key pressed and prevents the key's default; an undefined entry leaves the key alone

Facts:
- The window listener stays attached in a background tab; the tab is checked inside it
- Modifiers including Shift, key repeat, composition and already handled events are ignored, as are keys typed into a field or select
- Enter on a focused control such as a button or a row is left to that control
- An open dialog or picker is detected in the DOM; those of background tabs, under a `hidden` element, do not count

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/contexts/KeyScope.tsx`](../contexts/KeyScope.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](useEventListener.ts.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/ShellTerminal.tsx`](../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../features/pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/pi/session-page/useOverviewOnEntry.ts`](../features/pi/session-page/useOverviewOnEntry.ts.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](../features/pi/useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../features/pi/useThreadPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePlainKeys`](#interface-usePlainKeys) | function | ×6 | ×6 | Run the entry of the lower-case key pressed. An undefined entry leaves its key alone: use it where there is nothing to… | `src/frontend/hooks/usePlainKeys.ts:19-31` |

<a id="interface-usePlainKeys"></a>

**`usePlainKeys`** · `src/frontend/hooks/usePlainKeys.ts:19-31` · function · ×6 files · ×6 uses

```ts
export function usePlainKeys(shortcuts: Record<string, (() => void) | undefined>): void
```

Run the entry of the lower-case key pressed. An undefined entry leaves its key alone: use it where there is nothing to act on.
