# `src/frontend/features/pi/ShellNotices.tsx`

Shows the end of an agent's background shell session as one line in the transcript, and hides successful ones.

The pi-interactive-shell extension writes a notice into the thread whenever a background session ends. It is meant for the agent, so a session that ended with exit code 0 is left out: the user sees a failure with its exit code and duration, and a session without a reported exit code as finished.

Consumes:
- The interactive-shell-transfer custom message and its details (session, exit code, duration), read leniently

Provides:
- The check that tells the transcript which notices to leave out
- The one-line rendering of the others, registered when the module is imported

Facts:
- Hiding is not done by the renderer: the transcript must ask the check first, else a successful session shows as finished
- A notice without a session name keeps its original text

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
