# `src/frontend/features/factory/WaveOutcome.tsx`

What happened to a factory wave as a whole: its reviews, failed checks and the merged commit range

A wave is a group of tasks reviewed and merged together. This closes the wave's container on the board, below its tasks.

Consumes:
- The factory's wave records, whose reviews are mapped to the shared review row

Provides:
- The quiet button that opens an agent's session, also used for a wave's supervisor

Facts:
- Only failed gate runs are listed; passed ones are left out
- Reviews show newest first, with the newest one's findings open
- The session button is invisible until its row, a `group` element, is hovered or it has focus

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/features/conversation/tools/format.ts`](../conversation/tools/format.ts.md)
- [`src/frontend/features/factory/ReviewStep.tsx`](ReviewStep.tsx.md)
- [`src/frontend/features/factory/styles.ts`](styles.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/WaveTree.tsx`](WaveTree.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionButton`](#interface-SessionButton) | function | ×1 | ×1 | A link to a Pi session: quiet until its row is hovered or it has focus. | `src/frontend/features/factory/WaveOutcome.tsx:13-24` |
| [`WaveOutcome`](#interface-WaveOutcome) | function | ×1 | ×1 | What happened to a wave as a whole, below its tasks: its reviews newest first (the newest one's findings open, a link… | `src/frontend/features/factory/WaveOutcome.tsx:41-79` |

<a id="interface-SessionButton"></a>

**`SessionButton`** · `src/frontend/features/factory/WaveOutcome.tsx:13-24` · function · ×1 files · ×1 uses

```tsx
export function SessionButton({ label, sessionId, onOpenSession }: { label: string; sessionId: string; onOpenSession: (sessionId: string) => void })
```

A link to a Pi session: quiet until its row is hovered or it has focus.

<a id="interface-WaveOutcome"></a>

**`WaveOutcome`** · `src/frontend/features/factory/WaveOutcome.tsx:41-79` · function · ×1 files · ×1 uses

```tsx
export function WaveOutcome({ wave, onOpenSession }: { wave: FactoryWave; onOpenSession: (sessionId: string) => void })
```

What happened to a wave as a whole, below its tasks: its reviews newest first (the newest one's findings open, a link
to the reviewer's session when its id is known), the gate runs that failed, the commit range that reached the target.
Nothing when none of them happened yet.
