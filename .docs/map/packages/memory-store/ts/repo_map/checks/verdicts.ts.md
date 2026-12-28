# `packages/memory-store/ts/repo_map/checks/verdicts.ts`

Reads a checking agent's report on map pages into typed verdicts and refuses a malformed one.

Consumes:
- The last fenced `json` block of the report, with the lists `pages` and `documentation` and optionally `findings`

Provides:
- Typed verdicts, or an error naming the place of the first fault, which a retry can be told

Invariants:
- One fault refuses the whole block, so nothing half read is recorded
- It checks the shape; whether a verdict fits the stored page is decided by the check pass

Facts:
- The report names the root overview `.`, which is answered as the empty string, the map's own path for it
- A missing `findings` list is answered as null, because whether it is required depends on the run
- A correction may be empty, which means the wrong claim was deleted; an error or wrong documentation needs at least one evidence line

## Directory

- [`packages/memory-store/ts/repo_map/checks/`](../checks.md)

## Imports

- [`packages/memory-store/ts/repo_map/checks/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](../explore/findings.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/report-block.ts`](../scouting/report-block.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](check-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`parseVerdicts`](#interface-parseVerdicts) | function | ×1 | ×1 | Throws an Error naming the block's first fault; the root overview, "." in the block, is answered as "". | `packages/memory-store/ts/repo_map/checks/verdicts.ts:10-17` |

<a id="interface-parseVerdicts"></a>

**`parseVerdicts`** · `packages/memory-store/ts/repo_map/checks/verdicts.ts:10-17` · function · ×1 files · ×1 uses

```ts
export function parseVerdicts(report: string): Verdicts
```

Throws an Error naming the block's first fault; the root overview, "." in the block, is answered as "".
