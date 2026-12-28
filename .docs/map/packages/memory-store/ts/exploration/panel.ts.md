# `packages/memory-store/ts/exploration/panel.ts`

Decides what the Findings panel shows of a repository's recorded problems, and dismisses findings.

Sections, order and scope are decided here alone, so every reader draws what it gets.

Consumes:
- The repository's exploration logs in the memory store
- Git, to tell which findings are outdated
- Whether an explainer clean-up runs

Provides:
- The panel answer, finding details and dismissal

Facts:
- One panel read reads the reported log and every exploration log of the repository
- Git is asked once per answer, only for findings answered in full
- Its sources are the logs, the checkout's git state and the clean-up state, so a change notice has to cover all three
- Finding ids repeat between explorations, so a finding is named by exploration and id
- A damaged or unreadable exploration is left out, but a damaged log of reported findings fails the whole read; other errors are passed on

## Directory

- [`packages/memory-store/ts/exploration/`](../exploration.md)

## Imports

- [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md)
- [`packages/memory-store/ts/exploration/index.ts`](index.ts.md)
- [`packages/memory-store/ts/exploration/records.ts`](records.ts.md)
- [`packages/memory-store/ts/exploration/report-tool.ts`](report-tool.ts.md)
- [`packages/memory-store/ts/exploration/report.ts`](report.ts.md)
- [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md)
- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)

## Imported by

- [`packages/memory-store/ts/exploration/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FindingDetails`](#interface-FindingDetails) | interface | ×1 | ×0 |  | `packages/memory-store/ts/exploration/panel.ts:40-63` |
| [`FindingHead`](#interface-FindingHead) | interface | ×1 | ×0 |  | `packages/memory-store/ts/exploration/panel.ts:20-38` |
| [`FindingRef`](#interface-FindingRef) | interface | ×1 | ×0 | Ids are unique only within one exploration. | `packages/memory-store/ts/exploration/panel.ts:14-18` |
| [`FindingSection`](#interface-FindingSection) | interface | ×1 | ×0 |  | `packages/memory-store/ts/exploration/panel.ts:65-70` |
| [`FindingsPanel`](#interface-FindingsPanel) | interface | ×1 | ×0 |  | `packages/memory-store/ts/exploration/panel.ts:74-89` |
| [`PanelRequest`](#interface-PanelRequest) | interface | ×1 | ×0 |  | `packages/memory-store/ts/exploration/panel.ts:91-100` |
| [`PanelSection`](#interface-PanelSection) | type | ×1 | ×0 |  | `packages/memory-store/ts/exploration/panel.ts:72` |
| [`dismissFindings`](#interface-dismissFindings) | function | ×1 | ×0 | Resolves the open ones of `refs` as dropped; a blank `reason` is replaced by a standard one. | `packages/memory-store/ts/exploration/panel.ts:170-176` |
| [`readFindingDetails`](#interface-readFindingDetails) | function | ×1 | ×0 | The details of `refs` in the order asked; throws `not_found` for an unknown one. | `packages/memory-store/ts/exploration/panel.ts:157-167` |
| [`readFindingsPanel`](#interface-readFindingsPanel) | function | ×1 | ×0 | Leaves out an exploration whose stored data is damaged, but throws when that of the reported findings is. | `packages/memory-store/ts/exploration/panel.ts:115-154` |

<a id="interface-FindingDetails"></a>

**`FindingDetails`** · `packages/memory-store/ts/exploration/panel.ts:40-63` · interface · ×1 files · ×0 uses

```ts
export interface FindingDetails extends FindingRef
```

<a id="interface-FindingHead"></a>

**`FindingHead`** · `packages/memory-store/ts/exploration/panel.ts:20-38` · interface · ×1 files · ×0 uses

```ts
export interface FindingHead extends FindingRef
```

<a id="interface-FindingRef"></a>

**`FindingRef`** · `packages/memory-store/ts/exploration/panel.ts:14-18` · interface · ×1 files · ×0 uses

```ts
export interface FindingRef
```

Ids are unique only within one exploration.

<a id="interface-FindingSection"></a>

**`FindingSection`** · `packages/memory-store/ts/exploration/panel.ts:65-70` · interface · ×1 files · ×0 uses

```ts
export interface FindingSection
```

<a id="interface-FindingsPanel"></a>

**`FindingsPanel`** · `packages/memory-store/ts/exploration/panel.ts:74-89` · interface · ×1 files · ×0 uses

```ts
export interface FindingsPanel
```

<a id="interface-PanelRequest"></a>

**`PanelRequest`** · `packages/memory-store/ts/exploration/panel.ts:91-100` · interface · ×1 files · ×0 uses

```ts
export interface PanelRequest
```

<a id="interface-PanelSection"></a>

**`PanelSection`** · `packages/memory-store/ts/exploration/panel.ts:72` · type · ×1 files · ×0 uses

```ts
export type PanelSection
```

<a id="interface-dismissFindings"></a>

**`dismissFindings`** · `packages/memory-store/ts/exploration/panel.ts:170-176` · function · ×1 files · ×0 uses

```ts
export async function dismissFindings(refs: readonly FindingRef[], reason: string, by: string, options: StoreOptions = {}): Promise<void>
```

Resolves the open ones of `refs` as dropped; a blank `reason` is replaced by a standard one.

<a id="interface-readFindingDetails"></a>

**`readFindingDetails`** · `packages/memory-store/ts/exploration/panel.ts:157-167` · function · ×1 files · ×0 uses

```ts
export async function readFindingDetails(refs: readonly FindingRef[], directory: string, options: StoreOptions = {}): Promise<FindingDetails[]>
```

The details of `refs` in the order asked; throws `not_found` for an unknown one.

<a id="interface-readFindingsPanel"></a>

**`readFindingsPanel`** · `packages/memory-store/ts/exploration/panel.ts:115-154` · function · ×1 files · ×0 uses

```ts
export async function readFindingsPanel(repository: string, request: PanelRequest, options: StoreOptions = {}): Promise<FindingsPanel>
```

Leaves out an exploration whose stored data is damaged, but throws when that of the reported findings is.
