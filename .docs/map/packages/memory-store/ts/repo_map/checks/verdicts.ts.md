# `packages/memory-store/ts/repo_map/checks/verdicts.ts`

Reads the verdicts of a checking scout: the last fenced `json` block of its report, as typed values.

## Directory

- [`packages/memory-store/ts/repo_map/checks/`](../checks.md)

## Imports

- [`packages/memory-store/ts/repo_map/checks/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](../explore/findings.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report-block.ts`](../populate/report-block.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](check-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`parseVerdicts`](#interface-parseVerdicts) | function | ×1 | ×1 | Throws an Error saying what is wrong with the block. | `packages/memory-store/ts/repo_map/checks/verdicts.ts:19-26` |

<a id="interface-parseVerdicts"></a>

**`parseVerdicts`** · `packages/memory-store/ts/repo_map/checks/verdicts.ts:19-26` · function · ×1 files · ×1 uses

```ts
export function parseVerdicts(report: string): Verdicts
```

Throws an Error saying what is wrong with the block.
