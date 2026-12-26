# `packages/memory-store/ts/exploration/panel.ts`

What the app's Findings panel reads of a repository's explorations and dismisses in them; published through `index.ts`.…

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
| [`FindingDetails`](#interface-FindingDetails) | interface | ×1 | ×0 |  | `packages/memory-store/ts/exploration/panel.ts:47-70` |
| [`FindingHead`](#interface-FindingHead) | interface | ×1 | ×0 |  | `packages/memory-store/ts/exploration/panel.ts:27-45` |
| [`FindingRef`](#interface-FindingRef) | interface | ×1 | ×0 |  | `packages/memory-store/ts/exploration/panel.ts:21-25` |
| [`FindingSection`](#interface-FindingSection) | interface | ×1 | ×0 |  | `packages/memory-store/ts/exploration/panel.ts:72-77` |
| [`FindingsPanel`](#interface-FindingsPanel) | interface | ×1 | ×0 |  | `packages/memory-store/ts/exploration/panel.ts:81-96` |
| [`PanelRequest`](#interface-PanelRequest) | interface | ×1 | ×0 |  | `packages/memory-store/ts/exploration/panel.ts:98-107` |
| [`PanelSection`](#interface-PanelSection) | type | ×1 | ×0 |  | `packages/memory-store/ts/exploration/panel.ts:79` |
| [`dismissFindings`](#interface-dismissFindings) | function | ×1 | ×0 | Resolves the open ones of `refs` as dropped, log after log; findings already closed are left as they are. A blank… | `packages/memory-store/ts/exploration/panel.ts:180-186` |
| [`readFindingDetails`](#interface-readFindingDetails) | function | ×1 | ×0 | The details of `refs` in the order asked; throws `not_found` for an unknown one. | `packages/memory-store/ts/exploration/panel.ts:164-174` |
| [`readFindingsPanel`](#interface-readFindingsPanel) | function | ×1 | ×0 |  | `packages/memory-store/ts/exploration/panel.ts:122-161` |

<a id="interface-FindingDetails"></a>

**`FindingDetails`** · `packages/memory-store/ts/exploration/panel.ts:47-70` · interface · ×1 files · ×0 uses

```ts
export interface FindingDetails extends FindingRef
```

<a id="interface-FindingHead"></a>

**`FindingHead`** · `packages/memory-store/ts/exploration/panel.ts:27-45` · interface · ×1 files · ×0 uses

```ts
export interface FindingHead extends FindingRef
```

<a id="interface-FindingRef"></a>

**`FindingRef`** · `packages/memory-store/ts/exploration/panel.ts:21-25` · interface · ×1 files · ×0 uses

```ts
export interface FindingRef
```

<a id="interface-FindingSection"></a>

**`FindingSection`** · `packages/memory-store/ts/exploration/panel.ts:72-77` · interface · ×1 files · ×0 uses

```ts
export interface FindingSection
```

<a id="interface-FindingsPanel"></a>

**`FindingsPanel`** · `packages/memory-store/ts/exploration/panel.ts:81-96` · interface · ×1 files · ×0 uses

```ts
export interface FindingsPanel
```

<a id="interface-PanelRequest"></a>

**`PanelRequest`** · `packages/memory-store/ts/exploration/panel.ts:98-107` · interface · ×1 files · ×0 uses

```ts
export interface PanelRequest
```

<a id="interface-PanelSection"></a>

**`PanelSection`** · `packages/memory-store/ts/exploration/panel.ts:79` · type · ×1 files · ×0 uses

```ts
export type PanelSection
```

<a id="interface-dismissFindings"></a>

**`dismissFindings`** · `packages/memory-store/ts/exploration/panel.ts:180-186` · function · ×1 files · ×0 uses

```ts
export async function dismissFindings(refs: readonly FindingRef[], reason: string, by: string, options: StoreOptions = {}): Promise<void>
```

Resolves the open ones of `refs` as dropped, log after log; findings already closed are left as they are.
A blank `reason` is stored as "Dismissed without a reason".

<a id="interface-readFindingDetails"></a>

**`readFindingDetails`** · `packages/memory-store/ts/exploration/panel.ts:164-174` · function · ×1 files · ×0 uses

```ts
export async function readFindingDetails(refs: readonly FindingRef[], directory: string, options: StoreOptions = {}): Promise<FindingDetails[]>
```

The details of `refs` in the order asked; throws `not_found` for an unknown one.

<a id="interface-readFindingsPanel"></a>

**`readFindingsPanel`** · `packages/memory-store/ts/exploration/panel.ts:122-161` · function · ×1 files · ×0 uses

```ts
export async function readFindingsPanel(repository: string, request: PanelRequest, options: StoreOptions = {}): Promise<FindingsPanel>
```
