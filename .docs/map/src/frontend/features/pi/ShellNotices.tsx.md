# `src/frontend/features/pi/ShellNotices.tsx`

Renders pi-interactive-shell's background-session notices in the transcript and tells which ones stay out of it.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isSilentShellNotice`](#interface-isSilentShellNotice) | function | ×1 | ×1 | A background session that ended well: meant for the agent, the transcript leaves it out. | `src/frontend/features/pi/ShellNotices.tsx:12-16` |

<a id="interface-isSilentShellNotice"></a>

**`isSilentShellNotice`** · `src/frontend/features/pi/ShellNotices.tsx:12-16` · function · ×1 files · ×1 uses

```tsx
export function isSilentShellNotice(message: CustomMessage): boolean
```

A background session that ended well: meant for the agent, the transcript leaves it out.
