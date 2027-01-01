# `src/frontend/lib/client/api/findings.ts`

Backend calls to read, dismiss, reopen and clean up what agents found wrong or worth doing in a repository.

Consumes:
- Backend routes under `/api/pi/findings`, their answers unwrapped by `relayedDataOf`

Provides:
- The findings panel of a repository, optionally narrowed to agent sessions or an exploration
- Details of chosen findings in the order asked
- Dismissing with a reason, reopening, and starting a clean-up run

Facts:
- `repo` is any folder of the repository
- The panel's collapsed sections (`medium`, `closedByExplainer`) are filled only when named in `open`

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FindingRef`](#interface-FindingRef) | type | ×3 | ×21 |  | `src/frontend/lib/client/api/findings.ts:8` |
| [`FindingsPanel`](#interface-FindingsPanel) | type | ×3 | ×11 |  | `src/frontend/lib/client/api/findings.ts:6` |
| [`FindingHead`](#interface-FindingHead) | type | ×2 | ×16 |  | `src/frontend/lib/client/api/findings.ts:9` |
| [`Explanation`](#interface-Explanation) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:11` |
| [`FindingDetails`](#interface-FindingDetails) | type | ×1 | ×3 |  | `src/frontend/lib/client/api/findings.ts:10` |
| [`PanelSection`](#interface-PanelSection) | type | ×1 | ×1 | A collapsed section, filled only when asked for. | `src/frontend/lib/client/api/findings.ts:15` |
| [`dismissFindings`](#interface-dismissFindings) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:34-36` |
| [`readFindingDetails`](#interface-readFindingDetails) | function | ×1 | ×1 | The details of `findings` in the order asked. | `src/frontend/lib/client/api/findings.ts:28-32` |
| [`readFindingsPanel`](#interface-readFindingsPanel) | function | ×1 | ×1 | With `sessions` narrowed to the findings these agent sessions saw; `open` names the collapsed sections to fill. | `src/frontend/lib/client/api/findings.ts:18-25` |
| [`reopenFindings`](#interface-reopenFindings) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:38-40` |
| [`startFindingsCleanUp`](#interface-startFindingsCleanUp) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:42-44` |
| [`ExplanationState`](#interface-ExplanationState) | type | ×0 | ×0 |  | `src/frontend/lib/client/api/findings.ts:12` |
| [`FindingSection`](#interface-FindingSection) | type | ×0 | ×0 |  | `src/frontend/lib/client/api/findings.ts:7` |
| [`Level`](#interface-Level) | type | ×0 | ×0 |  | `src/frontend/lib/client/api/findings.ts:13` |

<a id="interface-FindingRef"></a>

**`FindingRef`** · `src/frontend/lib/client/api/findings.ts:8` · type · ×3 files · ×21 uses

```ts
export type FindingRef
```

<a id="interface-FindingsPanel"></a>

**`FindingsPanel`** · `src/frontend/lib/client/api/findings.ts:6` · type · ×3 files · ×11 uses

```ts
export type FindingsPanel
```

<a id="interface-FindingHead"></a>

**`FindingHead`** · `src/frontend/lib/client/api/findings.ts:9` · type · ×2 files · ×16 uses

```ts
export type FindingHead
```

<a id="interface-Explanation"></a>

**`Explanation`** · `src/frontend/lib/client/api/findings.ts:11` · type · ×1 files · ×1 uses

```ts
export type Explanation
```

<a id="interface-FindingDetails"></a>

**`FindingDetails`** · `src/frontend/lib/client/api/findings.ts:10` · type · ×1 files · ×3 uses

```ts
export type FindingDetails
```

<a id="interface-PanelSection"></a>

**`PanelSection`** · `src/frontend/lib/client/api/findings.ts:15` · type · ×1 files · ×1 uses

```ts
export type PanelSection
```

A collapsed section, filled only when asked for.

<a id="interface-dismissFindings"></a>

**`dismissFindings`** · `src/frontend/lib/client/api/findings.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function dismissFindings(repo: string, findings: readonly FindingRef[], reason: string): Promise<void>
```

<a id="interface-readFindingDetails"></a>

**`readFindingDetails`** · `src/frontend/lib/client/api/findings.ts:28-32` · function · ×1 files · ×1 uses

```ts
export async function readFindingDetails(repo: string, findings: readonly FindingRef[]): Promise<FindingDetails[]>
```

The details of `findings` in the order asked.

<a id="interface-readFindingsPanel"></a>

**`readFindingsPanel`** · `src/frontend/lib/client/api/findings.ts:18-25` · function · ×1 files · ×1 uses

```ts
export async function readFindingsPanel(
  repo: string,
  request: { sessions?: readonly string[]; exploration?: string; open?: readonly PanelSection[] },
): Promise<FindingsPanel>
```

With `sessions` narrowed to the findings these agent sessions saw; `open` names the collapsed sections to fill.

<a id="interface-reopenFindings"></a>

**`reopenFindings`** · `src/frontend/lib/client/api/findings.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function reopenFindings(repo: string, findings: readonly FindingRef[]): Promise<void>
```

<a id="interface-startFindingsCleanUp"></a>

**`startFindingsCleanUp`** · `src/frontend/lib/client/api/findings.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function startFindingsCleanUp(repo: string): Promise<void>
```

<a id="interface-ExplanationState"></a>

**`ExplanationState`** · `src/frontend/lib/client/api/findings.ts:12` · type · ×0 files · ×0 uses

```ts
export type ExplanationState
```

<a id="interface-FindingSection"></a>

**`FindingSection`** · `src/frontend/lib/client/api/findings.ts:7` · type · ×0 files · ×0 uses

```ts
export type FindingSection
```

<a id="interface-Level"></a>

**`Level`** · `src/frontend/lib/client/api/findings.ts:13` · type · ×0 files · ×0 uses

```ts
export type Level
```
