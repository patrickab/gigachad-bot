# `src/frontend/features/pi/tools/format.ts`

One-line pass-through re-exporting the conversation feature's tool format helpers under the old Pi path.

Contains only `export * from "@/features/conversation/tools/format"`. Importers use only formatDuration: features/factory/ReviewStep.tsx, TaskTimeline.tsx, WaveOutcome.tsx and features/pi/FactoryTool.tsx.

Consumes:
- features/conversation/tools/format

Provides:
- formatDuration (seconds label `0.4s`/`12s`) and the rest of conversation/tools/format as re-exports

Facts:
- features/factory may import features/pi but not features/conversation (eslint crossFeature list), which is why factory reaches formatDuration through this shim
- Two other formatDuration functions with different output exist: lib/domain/factory.ts and features/pi/subagents.ts

## Directory

- [`src/frontend/features/pi/tools/`](../tools.md)

## Imports

- [`src/frontend/features/conversation/tools/format.ts`](../../conversation/tools/format.ts.md)

## Imported by

- [`src/frontend/features/factory/ReviewStep.tsx`](../../factory/ReviewStep.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](../../factory/TaskTimeline.tsx.md)
- [`src/frontend/features/factory/WaveOutcome.tsx`](../../factory/WaveOutcome.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](../FactoryTool.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`formatDuration`](../../conversation/tools/format.ts.md#interface-formatDuration) | re-export | ×4 | ×4 | from src/frontend/features/conversation/tools/format.ts | `src/frontend/features/pi/tools/format.ts:1` |

<a id="interface-formatDuration"></a>

**`formatDuration`** · `src/frontend/features/pi/tools/format.ts:1` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/features/conversation/tools/format.ts`](../../conversation/tools/format.ts.md#interface-formatDuration)
