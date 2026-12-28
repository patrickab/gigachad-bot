# `src/frontend/hooks/usePlainKeys.ts`

Shortcuts of a single key without a modifier. They are heard only while the tab is in front and for the caller's own…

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
- [`src/frontend/features/pi/useThreadBrowser.tsx`](../features/pi/useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../features/pi/useThreadPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePlainKeys`](#interface-usePlainKeys) | function | ×5 | ×5 | Run the entry of the lower-case key pressed. An undefined entry leaves its key alone: use it where there is nothing to… | `src/frontend/hooks/usePlainKeys.ts:16-26` |

<a id="interface-usePlainKeys"></a>

**`usePlainKeys`** · `src/frontend/hooks/usePlainKeys.ts:16-26` · function · ×5 files · ×5 uses

```ts
export function usePlainKeys(shortcuts: Record<string, (() => void) | undefined>): void
```

Run the entry of the lower-case key pressed. An undefined entry leaves its key alone: use it where there is nothing to act on.
