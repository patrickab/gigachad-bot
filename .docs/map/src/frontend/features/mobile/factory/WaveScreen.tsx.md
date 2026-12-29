# `src/frontend/features/mobile/factory/WaveScreen.tsx`

The phone's page of one factory wave: goal, tasks and reviews, with actions and a message field.

A wave is a group of factory tasks built together; the message field writes to its orchestrator, the agent that leads it.

Consumes:
- The repository's wave list and the wave's detail
- The `waves.message` action, offered while the detail's actions include it

Provides:
- Following a wave from the phone, opening its started tasks, retrying or cancelling it and messaging its orchestrator

Facts:
- Actions and the message field appear only once both the wave's list row and its detail are loaded
- A task without a task id yet is shown but leads nowhere
- Reviews are shown in reverse order of the detail's list

## Directory

- [`src/frontend/features/mobile/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../../../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/factory/states.ts`](../../factory/states.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../../factory/useFactoryTasks.ts.md)
- [`src/frontend/features/factory/waveTree.ts`](../../factory/waveTree.ts.md)
- [`src/frontend/features/mobile/MobileComposer.tsx`](../MobileComposer.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../MobileScreen.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryRows.tsx`](FactoryRows.tsx.md)
- [`src/frontend/features/mobile/factory/retryCancelMenu.tsx`](retryCancelMenu.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/app/m/wave/page.tsx`](../../../app/m/wave/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaveScreen`](#interface-WaveScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/WaveScreen.tsx:61-87` |

<a id="interface-WaveScreen"></a>

**`WaveScreen`** · `src/frontend/features/mobile/factory/WaveScreen.tsx:61-87` · function · ×1 files · ×1 uses

```tsx
export function WaveScreen({ repo, waveId }: { repo: string; waveId: string })
```
