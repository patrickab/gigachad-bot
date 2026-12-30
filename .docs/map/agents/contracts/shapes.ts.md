# `agents/contracts/shapes.ts`

Defines the shapes several hand-over contracts and factory answers share, such as review findings and severities.

Consumes:
- Schema builders of `harness-bridge/schema`

Provides:
- The review severities critical, high and medium, of which only critical and high reject a review
- Reading of the older severity names blocker, major and minor
- Shapes of review findings, their answers and rulings, decisions, and problems found by exploring the code
- The `reads` list, by which whoever hands work on names the map paths the receiver starts with, each in the reduced view unless `full`
- The impact levels and exploration categories

Invariants:
- Older severity names stay readable, because older records and threads hold them
- Severities are listed most severe first
- Impact levels are not review severities, although the names match

Facts:
- A finding's failing scenario and fix are nullable because older records lack them
- Texts described as not blank are checked by the schema only where they use the non-blank shape or a minimum length
- The schema refuses neither a blank nor a repeated `reads` path: agent-factory's receivers do

## Directory

- [`agents/contracts/`](../contracts.md)

## Imported by

- [`agents/contracts/architect-done.ts`](architect-done.ts.md)
- [`agents/contracts/code-findings.ts`](code-findings.ts.md)
- [`agents/contracts/coder-done.ts`](coder-done.ts.md)
- [`agents/contracts/finding-outcomes.ts`](finding-outcomes.ts.md)
- [`agents/contracts/index.ts`](index.ts.md)
- [`agents/contracts/orchestration-done.ts`](orchestration-done.ts.md)
- [`agents/contracts/page-verdicts.ts`](page-verdicts.ts.md)
- [`agents/contracts/rule-on-findings.ts`](rule-on-findings.ts.md)
- [`agents/contracts/submit-verdict.ts`](submit-verdict.ts.md)
- [`agents/contracts/workflow-list.ts`](workflow-list.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`filledText`](#interface-filledText) | constant | ×3 | ×16 | A text that must not be blank. | `agents/contracts/shapes.ts:5` |
| [`IMPACTS`](#interface-IMPACTS) | constant | ×2 | ×1 | How much a finding matters; no severity of a review. | `agents/contracts/shapes.ts:19` |
| [`codeFinding`](#interface-codeFinding) | constant | ×2 | ×2 | A problem of the code that an agent reports for an exploration. | `agents/contracts/shapes.ts:132-158` |
| [`earlierFinding`](#interface-earlierFinding) | constant | ×2 | ×2 |  | `agents/contracts/shapes.ts:79-83` |
| [`findingAnswer`](#interface-findingAnswer) | constant | ×2 | ×2 |  | `agents/contracts/shapes.ts:27-31` |
| [`findingRuling`](#interface-findingRuling) | constant | ×2 | ×2 |  | `agents/contracts/shapes.ts:93-96` |
| [`readEntry`](#interface-readEntry) | constant | ×2 | ×1 |  | `agents/contracts/shapes.ts:7-10` |
| [`severity`](#interface-severity) | constant | ×2 | ×2 |  | `agents/contracts/shapes.ts:44-46` |
| [`AUDIENCE_ENTRY`](#interface-AUDIENCE_ENTRY) | constant | ×1 | ×1 |  | `agents/contracts/shapes.ts:113-118` |
| [`EXPLORATION_CATEGORIES`](#interface-EXPLORATION_CATEGORIES) | constant | ×1 | ×0 |  | `agents/contracts/shapes.ts:21` |
| [`EarlierFinding`](#interface-EarlierFinding) | type | ×1 | ×0 |  | `agents/contracts/shapes.ts:84` |
| [`Finding`](#interface-Finding) | type | ×1 | ×0 |  | `agents/contracts/shapes.ts:77` |
| [`FindingAnswer`](#interface-FindingAnswer) | type | ×1 | ×0 |  | `agents/contracts/shapes.ts:33` |
| [`FindingRuling`](#interface-FindingRuling) | type | ×1 | ×0 |  | `agents/contracts/shapes.ts:97` |
| [`FindingToSettle`](#interface-FindingToSettle) | type | ×1 | ×0 |  | `agents/contracts/shapes.ts:105` |
| [`KEYED_DECISION`](#interface-KEYED_DECISION) | constant | ×1 | ×1 |  | `agents/contracts/shapes.ts:107-111` |
| [`Reads`](#interface-Reads) | type | ×1 | ×0 |  | `agents/contracts/shapes.ts:16` |
| [`SEVERITIES`](#interface-SEVERITIES) | constant | ×1 | ×0 | Most severe first. | `agents/contracts/shapes.ts:42` |
| [`Severity`](#interface-Severity) | type | ×1 | ×0 |  | `agents/contracts/shapes.ts:47` |
| [`decision`](#interface-decision) | constant | ×1 | ×1 | A decision with the reason a later reader needs; the receiver refuses a blank one. | `agents/contracts/shapes.ts:36-39` |
| [`findSeverity`](#interface-findSeverity) | function | ×1 | ×0 | The severity of a stored or received name, an older one included; undefined on a name that never was one. | `agents/contracts/shapes.ts:56-58` |
| [`finding`](#interface-finding) | constant | ×1 | ×1 |  | `agents/contracts/shapes.ts:67-76` |
| [`findingToSettle`](#interface-findingToSettle) | constant | ×1 | ×1 |  | `agents/contracts/shapes.ts:99-104` |
| [`isRejecting`](#interface-isRejecting) | constant | ×1 | ×0 | Whether a finding of this severity rejects a review and starts a fix round. | `agents/contracts/shapes.ts:50` |
| [`readSeverity`](#interface-readSeverity) | function | ×1 | ×0 | As `findSeverity`, but throws on a name that never was a severity. | `agents/contracts/shapes.ts:61-65` |
| [`reads`](#interface-reads) | constant | ×1 | ×0 |  | `agents/contracts/shapes.ts:12-15` |
| [`ruling`](#interface-ruling) | constant | ×1 | ×1 |  | `agents/contracts/shapes.ts:91` |

<a id="interface-filledText"></a>

**`filledText`** · `agents/contracts/shapes.ts:5` · constant · ×3 files · ×16 uses

```ts
export const filledText
```

A text that must not be blank.

<a id="interface-IMPACTS"></a>

**`IMPACTS`** · `agents/contracts/shapes.ts:19` · constant · ×2 files · ×1 uses

```ts
export const IMPACTS
```

How much a finding matters; no severity of a review.

<a id="interface-codeFinding"></a>

**`codeFinding`** · `agents/contracts/shapes.ts:132-158` · constant · ×2 files · ×2 uses

```ts
export const codeFinding
```

A problem of the code that an agent reports for an exploration.

<a id="interface-earlierFinding"></a>

**`earlierFinding`** · `agents/contracts/shapes.ts:79-83` · constant · ×2 files · ×2 uses

```ts
export const earlierFinding
```

<a id="interface-findingAnswer"></a>

**`findingAnswer`** · `agents/contracts/shapes.ts:27-31` · constant · ×2 files · ×2 uses

```ts
export const findingAnswer
```

<a id="interface-findingRuling"></a>

**`findingRuling`** · `agents/contracts/shapes.ts:93-96` · constant · ×2 files · ×2 uses

```ts
export const findingRuling
```

<a id="interface-readEntry"></a>

**`readEntry`** · `agents/contracts/shapes.ts:7-10` · constant · ×2 files · ×1 uses

```ts
export const readEntry
```

<a id="interface-severity"></a>

**`severity`** · `agents/contracts/shapes.ts:44-46` · constant · ×2 files · ×2 uses

```ts
export const severity
```

<a id="interface-AUDIENCE_ENTRY"></a>

**`AUDIENCE_ENTRY`** · `agents/contracts/shapes.ts:113-118` · constant · ×1 files · ×1 uses

```ts
export const AUDIENCE_ENTRY
```

<a id="interface-EXPLORATION_CATEGORIES"></a>

**`EXPLORATION_CATEGORIES`** · `agents/contracts/shapes.ts:21` · constant · ×1 files · ×0 uses

```ts
export const EXPLORATION_CATEGORIES
```

<a id="interface-EarlierFinding"></a>

**`EarlierFinding`** · `agents/contracts/shapes.ts:84` · type · ×1 files · ×0 uses

```ts
export type EarlierFinding
```

<a id="interface-Finding"></a>

**`Finding`** · `agents/contracts/shapes.ts:77` · type · ×1 files · ×0 uses

```ts
export type Finding
```

<a id="interface-FindingAnswer"></a>

**`FindingAnswer`** · `agents/contracts/shapes.ts:33` · type · ×1 files · ×0 uses

```ts
export type FindingAnswer
```

<a id="interface-FindingRuling"></a>

**`FindingRuling`** · `agents/contracts/shapes.ts:97` · type · ×1 files · ×0 uses

```ts
export type FindingRuling
```

<a id="interface-FindingToSettle"></a>

**`FindingToSettle`** · `agents/contracts/shapes.ts:105` · type · ×1 files · ×0 uses

```ts
export type FindingToSettle
```

<a id="interface-KEYED_DECISION"></a>

**`KEYED_DECISION`** · `agents/contracts/shapes.ts:107-111` · constant · ×1 files · ×1 uses

```ts
export const KEYED_DECISION
```

<a id="interface-Reads"></a>

**`Reads`** · `agents/contracts/shapes.ts:16` · type · ×1 files · ×0 uses

```ts
export type Reads
```

<a id="interface-SEVERITIES"></a>

**`SEVERITIES`** · `agents/contracts/shapes.ts:42` · constant · ×1 files · ×0 uses

```ts
export const SEVERITIES
```

Most severe first.

<a id="interface-Severity"></a>

**`Severity`** · `agents/contracts/shapes.ts:47` · type · ×1 files · ×0 uses

```ts
export type Severity
```

<a id="interface-decision"></a>

**`decision`** · `agents/contracts/shapes.ts:36-39` · constant · ×1 files · ×1 uses

```ts
export const decision
```

A decision with the reason a later reader needs; the receiver refuses a blank one.

<a id="interface-findSeverity"></a>

**`findSeverity`** · `agents/contracts/shapes.ts:56-58` · function · ×1 files · ×0 uses

```ts
export function findSeverity(name: string): Severity | undefined
```

The severity of a stored or received name, an older one included; undefined on a name that never was one.

<a id="interface-finding"></a>

**`finding`** · `agents/contracts/shapes.ts:67-76` · constant · ×1 files · ×1 uses

```ts
export const finding
```

<a id="interface-findingToSettle"></a>

**`findingToSettle`** · `agents/contracts/shapes.ts:99-104` · constant · ×1 files · ×1 uses

```ts
export const findingToSettle
```

<a id="interface-isRejecting"></a>

**`isRejecting`** · `agents/contracts/shapes.ts:50` · constant · ×1 files · ×0 uses

```ts
export const isRejecting
```

Whether a finding of this severity rejects a review and starts a fix round.

<a id="interface-readSeverity"></a>

**`readSeverity`** · `agents/contracts/shapes.ts:61-65` · function · ×1 files · ×0 uses

```ts
export function readSeverity(name: string): Severity
```

As `findSeverity`, but throws on a name that never was a severity.

<a id="interface-reads"></a>

**`reads`** · `agents/contracts/shapes.ts:12-15` · constant · ×1 files · ×0 uses

```ts
export const reads
```

<a id="interface-ruling"></a>

**`ruling`** · `agents/contracts/shapes.ts:91` · constant · ×1 files · ×1 uses

```ts
export const ruling
```
