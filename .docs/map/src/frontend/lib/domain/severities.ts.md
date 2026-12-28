# `src/frontend/lib/domain/severities.ts`

The severities of review findings: their names, their rank, which of them reject, and reading a recorded or received…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/features/factory/ReviewStep.tsx`](../../features/factory/ReviewStep.tsx.md)
- [`src/frontend/features/factory/factoryDetail.ts`](../../features/factory/factoryDetail.ts.md)
- [`src/frontend/features/factory/taskBrief.ts`](../../features/factory/taskBrief.ts.md)
- [`src/frontend/features/pi/FactoryCard.tsx`](../../features/pi/FactoryCard.tsx.md)
- [`src/frontend/features/pi/factoryCard.ts`](../../features/pi/factoryCard.ts.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](../../features/threads/WorkspaceSteps.tsx.md)
- [`src/frontend/features/threads/mergeSteps.ts`](../../features/threads/mergeSteps.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SEVERITIES`](#interface-SEVERITIES) | constant | ×3 | ×4 | Most severe first. | `src/frontend/lib/domain/severities.ts:4` |
| [`Severity`](#interface-Severity) | type | ×3 | ×3 |  | `src/frontend/lib/domain/severities.ts:6` |
| [`withReadSeverities`](#interface-withReadSeverities) | function | ×3 | ×3 | The findings of an answer, which an older factory release may have sent, under today's names; an unknown name stays as… | `src/frontend/lib/domain/severities.ts:21-23` |
| [`isRejecting`](#interface-isRejecting) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/severities.ts:10` |
| [`SEVERITY_NAMES`](#interface-SEVERITY_NAMES) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/severities.ts:8` |
| [`readSeverity`](#interface-readSeverity) | function | ×1 | ×1 | The severity a name stands for, an older one included; null for a name that is none. | `src/frontend/lib/domain/severities.ts:16-18` |
| [`severityCountLabel`](#interface-severityCountLabel) | constant | ×1 | ×1 | How many findings of a severity, e.g. "2 critical". | `src/frontend/lib/domain/severities.ts:26` |

<a id="interface-SEVERITIES"></a>

**`SEVERITIES`** · `src/frontend/lib/domain/severities.ts:4` · constant · ×3 files · ×4 uses

```ts
export const SEVERITIES
```

Most severe first.

<a id="interface-Severity"></a>

**`Severity`** · `src/frontend/lib/domain/severities.ts:6` · type · ×3 files · ×3 uses

```ts
export type Severity
```

<a id="interface-withReadSeverities"></a>

**`withReadSeverities`** · `src/frontend/lib/domain/severities.ts:21-23` · function · ×3 files · ×3 uses

```ts
export function withReadSeverities<Finding extends { severity: Severity }>(findings: readonly Finding[]): Finding[]
```

The findings of an answer, which an older factory release may have sent, under today's names; an unknown name stays as it is.

<a id="interface-isRejecting"></a>

**`isRejecting`** · `src/frontend/lib/domain/severities.ts:10` · constant · ×2 files · ×2 uses

```ts
export const isRejecting
```

<a id="interface-SEVERITY_NAMES"></a>

**`SEVERITY_NAMES`** · `src/frontend/lib/domain/severities.ts:8` · constant · ×1 files · ×2 uses

```ts
export const SEVERITY_NAMES: Record<Severity, string>
```

<a id="interface-readSeverity"></a>

**`readSeverity`** · `src/frontend/lib/domain/severities.ts:16-18` · function · ×1 files · ×1 uses

```ts
export function readSeverity(name: unknown): Severity | null
```

The severity a name stands for, an older one included; null for a name that is none.

<a id="interface-severityCountLabel"></a>

**`severityCountLabel`** · `src/frontend/lib/domain/severities.ts:26` · constant · ×1 files · ×1 uses

```ts
export const severityCountLabel
```

How many findings of a severity, e.g. "2 critical".
