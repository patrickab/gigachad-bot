# `src/frontend/lib/client/api/findings.ts`

The findings of a repository's explorations through the backend relay `/api/pi/findings*` (contract findings-panel):…

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FindingsPanel`](#interface-FindingsPanel) | type | ×3 | ×11 |  | `src/frontend/lib/client/api/findings.ts:8` |
| [`Explanation`](#interface-Explanation) | type | ×2 | ×2 |  | `src/frontend/lib/client/api/findings.ts:13` |
| [`FindingDetails`](#interface-FindingDetails) | type | ×2 | ×4 |  | `src/frontend/lib/client/api/findings.ts:12` |
| [`FindingHead`](#interface-FindingHead) | type | ×2 | ×9 |  | `src/frontend/lib/client/api/findings.ts:11` |
| [`FindingRef`](#interface-FindingRef) | type | ×2 | ×23 |  | `src/frontend/lib/client/api/findings.ts:10` |
| [`PanelSection`](#interface-PanelSection) | type | ×2 | ×6 | A collapsed section, filled only when asked for. | `src/frontend/lib/client/api/findings.ts:17` |
| [`readFindingDetails`](#interface-readFindingDetails) | function | ×2 | ×2 | The details of `findings` in the order asked. | `src/frontend/lib/client/api/findings.ts:30-34` |
| [`FindingSection`](#interface-FindingSection) | type | ×1 | ×2 |  | `src/frontend/lib/client/api/findings.ts:9` |
| [`Level`](#interface-Level) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:15` |
| [`dismissFindings`](#interface-dismissFindings) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:36-38` |
| [`readFindingsPanel`](#interface-readFindingsPanel) | function | ×1 | ×1 | With `sessions` narrowed to the findings these agent sessions saw; `open` names the collapsed sections to fill. | `src/frontend/lib/client/api/findings.ts:20-27` |
| [`reopenFindings`](#interface-reopenFindings) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:40-42` |
| [`startFindingsCleanUp`](#interface-startFindingsCleanUp) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:44-46` |
| [`ExplanationState`](#interface-ExplanationState) | type | ×0 | ×0 |  | `src/frontend/lib/client/api/findings.ts:14` |

<a id="interface-FindingsPanel"></a>

**`FindingsPanel`** · `src/frontend/lib/client/api/findings.ts:8` · type · ×3 files · ×11 uses

```ts
export type FindingsPanel
```

<a id="interface-Explanation"></a>

**`Explanation`** · `src/frontend/lib/client/api/findings.ts:13` · type · ×2 files · ×2 uses

```ts
export type Explanation
```

<a id="interface-FindingDetails"></a>

**`FindingDetails`** · `src/frontend/lib/client/api/findings.ts:12` · type · ×2 files · ×4 uses

```ts
export type FindingDetails
```

<a id="interface-FindingHead"></a>

**`FindingHead`** · `src/frontend/lib/client/api/findings.ts:11` · type · ×2 files · ×9 uses

```ts
export type FindingHead
```

<a id="interface-FindingRef"></a>

**`FindingRef`** · `src/frontend/lib/client/api/findings.ts:10` · type · ×2 files · ×23 uses

```ts
export type FindingRef
```

<a id="interface-PanelSection"></a>

**`PanelSection`** · `src/frontend/lib/client/api/findings.ts:17` · type · ×2 files · ×6 uses

```ts
export type PanelSection
```

A collapsed section, filled only when asked for.

<a id="interface-readFindingDetails"></a>

**`readFindingDetails`** · `src/frontend/lib/client/api/findings.ts:30-34` · function · ×2 files · ×2 uses

```ts
export async function readFindingDetails(repo: string, findings: readonly FindingRef[]): Promise<FindingDetails[]>
```

The details of `findings` in the order asked.

<a id="interface-FindingSection"></a>

**`FindingSection`** · `src/frontend/lib/client/api/findings.ts:9` · type · ×1 files · ×2 uses

```ts
export type FindingSection
```

<a id="interface-Level"></a>

**`Level`** · `src/frontend/lib/client/api/findings.ts:15` · type · ×1 files · ×1 uses

```ts
export type Level
```

<a id="interface-dismissFindings"></a>

**`dismissFindings`** · `src/frontend/lib/client/api/findings.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function dismissFindings(repo: string, findings: readonly FindingRef[], reason: string): Promise<void>
```

<a id="interface-readFindingsPanel"></a>

**`readFindingsPanel`** · `src/frontend/lib/client/api/findings.ts:20-27` · function · ×1 files · ×1 uses

```ts
export async function readFindingsPanel(
  repo: string,
  request: { sessions?: readonly string[]; exploration?: string; open?: readonly PanelSection[] },
): Promise<FindingsPanel>
```

With `sessions` narrowed to the findings these agent sessions saw; `open` names the collapsed sections to fill.

<a id="interface-reopenFindings"></a>

**`reopenFindings`** · `src/frontend/lib/client/api/findings.ts:40-42` · function · ×1 files · ×1 uses

```ts
export async function reopenFindings(repo: string, findings: readonly FindingRef[]): Promise<void>
```

<a id="interface-startFindingsCleanUp"></a>

**`startFindingsCleanUp`** · `src/frontend/lib/client/api/findings.ts:44-46` · function · ×1 files · ×1 uses

```ts
export async function startFindingsCleanUp(repo: string): Promise<void>
```

<a id="interface-ExplanationState"></a>

**`ExplanationState`** · `src/frontend/lib/client/api/findings.ts:14` · type · ×0 files · ×0 uses

```ts
export type ExplanationState
```
