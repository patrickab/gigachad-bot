# `packages/memory-store/ts/repo_map/checks/verdicts.ts`

Reads a checking agent's answer on map pages into typed verdicts and refuses a malformed one.

Consumes:
- The answer by the contract `page_verdicts`: the typed value, else the last fenced `json` block of the report
- The check of proposed findings against the finding record's rules

Provides:
- Verdicts, wrong documentation and findings in the shapes the check pass records, or an error naming the fault, which a retry can be told

Invariants:
- One fault, a finding that breaks a rule included, refuses the whole answer, so nothing half read is recorded
- Whether a verdict fits the stored page is decided by the check pass

Facts:
- The answer names the root overview `.`, which is turned into the empty string, the map's own path for it
- A missing `findings` list is answered as null, because whether it is required depends on the run

## Directory

- [`packages/memory-store/ts/repo_map/checks/`](../checks.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/checks/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](../explore/findings.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](check-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readVerdicts`](#interface-readVerdicts) | function | ×1 | ×1 | Throws an Error saying what is wrong with the answer. | `packages/memory-store/ts/repo_map/checks/verdicts.ts:13-25` |

<a id="interface-readVerdicts"></a>

**`readVerdicts`** · `packages/memory-store/ts/repo_map/checks/verdicts.ts:13-25` · function · ×1 files · ×1 uses

```ts
export function readVerdicts(given: AgentAnswer): Verdicts
```

Throws an Error saying what is wrong with the answer.
