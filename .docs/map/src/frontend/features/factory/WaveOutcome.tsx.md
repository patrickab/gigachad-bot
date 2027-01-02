# `src/frontend/features/factory/WaveOutcome.tsx`

What happened to a factory wave as a whole: its reviews, failed checks and the merged commit range

A wave is a group of tasks reviewed and merged together. This closes the wave's container on the board, below its tasks.

Consumes:
- The reviews, gate runs and merge of the wave's detail (`waves.get`), its reviews mapped to the shared review row

Provides:
- The quiet button that opens an agent's session, also used for a wave's supervisor

Facts:
- Only failed gate runs are listed; passed ones are left out
- Reviews show newest first, with the newest one's findings open
- With a mouse the session button is invisible until its row, a `group` element, is hovered or it has focus; on a device without hover it stays visible

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/controlClasses.ts`](../../components/ui/controlClasses.ts.md)
- [`src/frontend/features/factory/ReviewStep.tsx`](ReviewStep.tsx.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/WaveTree.tsx`](WaveTree.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionButton`](#interface-SessionButton) | function | ×1 | ×1 | Shows once its row, a `group`, is hovered or it has focus. | `src/frontend/features/factory/WaveOutcome.tsx:11-22` |
| [`WaveOutcome`](#interface-WaveOutcome) | function | ×1 | ×1 | The wave's reviews, newest first, its failed gate runs and the merged commit range; nothing while there is none of them. | `src/frontend/features/factory/WaveOutcome.tsx:33-66` |

<a id="interface-SessionButton"></a>

**`SessionButton`** · `src/frontend/features/factory/WaveOutcome.tsx:11-22` · function · ×1 files · ×1 uses

```tsx
export function SessionButton({ label, sessionId, onOpenSession }: { label: string; sessionId: string; onOpenSession: (sessionId: string) => void })
```

Shows once its row, a `group`, is hovered or it has focus.

<a id="interface-WaveOutcome"></a>

**`WaveOutcome`** · `src/frontend/features/factory/WaveOutcome.tsx:33-66` · function · ×1 files · ×1 uses

```tsx
export function WaveOutcome({ wave, onOpenSession }: { wave: Pick<FactoryWave, "reviews" | "gates" | "merge">; onOpenSession: (sessionId: string) => void })
```

The wave's reviews, newest first, its failed gate runs and the merged commit range; nothing while there is none of them.
