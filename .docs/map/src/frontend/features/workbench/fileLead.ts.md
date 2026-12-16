# `src/frontend/features/workbench/fileLead.ts`

?

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](FileChat.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fileLead`](#interface-fileLead) | function | ×3 | ×3 | The line that names the file at `path` to a new session in `cwd`: relative to `cwd` when inside it, else absolute. | `src/frontend/features/workbench/fileLead.ts:4-6` |
| [`canvasLead`](#interface-canvasLead) | function | ×1 | ×1 | The line that names canvas `key` to a new session: its file name. The session sees the canvas through screenshots only. | `src/frontend/features/workbench/fileLead.ts:15-17` |
| [`projectLead`](#interface-projectLead) | function | ×1 | ×1 | The line that names a LaTeX project to a new session in `cwd`: its folder (relative to `cwd` when inside it, else… | `src/frontend/features/workbench/fileLead.ts:9-12` |
| [`withoutFileLead`](#interface-withoutFileLead) | function | ×1 | ×1 | `text` without the `File:`, `Project:`, `Canvas:` or `Text:` lines a lead put in front of a first message, so session… | `src/frontend/features/workbench/fileLead.ts:20-22` |

<a id="interface-fileLead"></a>

**`fileLead`** · `src/frontend/features/workbench/fileLead.ts:4-6` · function · ×3 files · ×3 uses

```ts
export function fileLead(path: string, cwd: string): string
```

The line that names the file at `path` to a new session in `cwd`: relative to `cwd` when inside it, else absolute.

<a id="interface-canvasLead"></a>

**`canvasLead`** · `src/frontend/features/workbench/fileLead.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function canvasLead(key: string): string
```

The line that names canvas `key` to a new session: its file name. The session sees the canvas through screenshots only.

<a id="interface-projectLead"></a>

**`projectLead`** · `src/frontend/features/workbench/fileLead.ts:9-12` · function · ×1 files · ×1 uses

```ts
export function projectLead(folder: string, root: string | null, cwd: string): string
```

The line that names a LaTeX project to a new session in `cwd`: its folder (relative to `cwd` when inside it, else absolute) and its root file relative to the folder.

<a id="interface-withoutFileLead"></a>

**`withoutFileLead`** · `src/frontend/features/workbench/fileLead.ts:20-22` · function · ×1 files · ×1 uses

```ts
export function withoutFileLead(text: string): string
```

`text` without the `File:`, `Project:`, `Canvas:` or `Text:` lines a lead put in front of a first message, so session titles show the request.
