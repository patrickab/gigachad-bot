# `src/frontend/features/pi/tools/DiffView.tsx`

One-line pass-through re-exporting the conversation feature's DiffView module under the old Pi path.

Contains only `export * from "@/features/conversation/tools/DiffView"`. Its single importer is features/pi/FactoryTool.tsx (PairedResult).

Consumes:
- features/conversation/tools/DiffView

Provides:
- getResultDiff, PairedDiffResult, PairedResult (as re-exports; only PairedResult is imported)

Invariants:
- No logic of its own

## Directory

- [`src/frontend/features/pi/tools/`](../tools.md)

## Imports

- [`src/frontend/features/conversation/tools/DiffView.tsx`](../../conversation/tools/DiffView.tsx.md)

## Imported by

- [`src/frontend/features/pi/FactoryTool.tsx`](../FactoryTool.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PairedResult`](../../conversation/tools/DiffView.tsx.md#interface-PairedResult) | re-export | ×1 | ×1 | from src/frontend/features/conversation/tools/DiffView.tsx | `src/frontend/features/pi/tools/DiffView.tsx:1` |

<a id="interface-PairedResult"></a>

**`PairedResult`** · `src/frontend/features/pi/tools/DiffView.tsx:1` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/conversation/tools/DiffView.tsx`](../../conversation/tools/DiffView.tsx.md#interface-PairedResult)
