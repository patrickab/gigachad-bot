# `src/frontend/lib/domain/schedules.ts`

Converts between the scheduled task form's choices, such as weekdays at 08:00, and the backend's schedule.

Consumes:
- The generated API schema for tasks, runs and schedules

Provides:
- The task, run and schedule types
- A new form draft, the draft of a stored schedule, and the schedule of a draft (null while a needed field is empty)
- A short day-and-time label and the wall time of an instant in a timezone

Invariants:
- Form times are wall times of the schedule's timezone, not of this browser
- The cron strings `scheduleOf` writes must match the patterns `draftOf` reads, else a schedule reopens as raw cron

Facts:
- Biweekly is the weekly cron plus the `biweekly` flag
- Monthly offers days 1 to 28 only: cron skips the months without a 29th, 30th or 31st
- Cron expressions the form's patterns do not match open as the `cron` frequency
- `dayAndTime` is the exception to the timezone rule: it uses this browser's clocks

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../../features/schedules/TaskForm.tsx.md)
- [`src/frontend/lib/client/api/schedules.ts`](../client/api/schedules.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScheduledTask`](#interface-ScheduledTask) | type | ×3 | ×21 |  | `src/frontend/lib/domain/schedules.ts:6` |
| [`TaskDefinition`](#interface-TaskDefinition) | type | ×2 | ×3 |  | `src/frontend/lib/domain/schedules.ts:7` |
| [`TaskRun`](#interface-TaskRun) | type | ×2 | ×2 |  | `src/frontend/lib/domain/schedules.ts:8` |
| [`Frequency`](#interface-Frequency) | type | ×1 | ×2 |  | `src/frontend/lib/domain/schedules.ts:11` |
| [`MONTH_DAYS`](#interface-MONTH_DAYS) | constant | ×1 | ×1 | The days every month has: cron skips the months without a 29th, 30th or 31st. | `src/frontend/lib/domain/schedules.ts:38` |
| [`ScheduleDraft`](#interface-ScheduleDraft) | interface | ×1 | ×4 | What the form holds; only the fields of its `frequency` count. | `src/frontend/lib/domain/schedules.ts:14-28` |
| [`browserTimezone`](#interface-browserTimezone) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:42` |
| [`dayAndTime`](#interface-dayAndTime) | function | ×1 | ×4 | `Today 08:00`, `Tomorrow 08:00`, `Mon 08:00` within six days, else `12 May 08:00`, on this browser's clocks. | `src/frontend/lib/domain/schedules.ts:92-102` |
| [`draftOf`](#interface-draftOf) | function | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:55-73` |
| [`newScheduleDraft`](#interface-newScheduleDraft) | function | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:49-53` |
| [`scheduleOf`](#interface-scheduleOf) | function | ×1 | ×1 | The schedule a draft stands for, null while a field it needs is empty. | `src/frontend/lib/domain/schedules.ts:76-89` |
| [`Schedule`](#interface-Schedule) | type | ×0 | ×0 |  | `src/frontend/lib/domain/schedules.ts:9` |
| [`wallTime`](#interface-wallTime) | function | ×0 | ×0 | The time `iso` as `YYYY-MM-DDTHH:mm` on the clocks of `timezone`. | `src/frontend/lib/domain/schedules.ts:45-47` |

<a id="interface-ScheduledTask"></a>

**`ScheduledTask`** · `src/frontend/lib/domain/schedules.ts:6` · type · ×3 files · ×21 uses

```ts
export type ScheduledTask
```

<a id="interface-TaskDefinition"></a>

**`TaskDefinition`** · `src/frontend/lib/domain/schedules.ts:7` · type · ×2 files · ×3 uses

```ts
export type TaskDefinition
```

<a id="interface-TaskRun"></a>

**`TaskRun`** · `src/frontend/lib/domain/schedules.ts:8` · type · ×2 files · ×2 uses

```ts
export type TaskRun
```

<a id="interface-Frequency"></a>

**`Frequency`** · `src/frontend/lib/domain/schedules.ts:11` · type · ×1 files · ×2 uses

```ts
export type Frequency
```

<a id="interface-MONTH_DAYS"></a>

**`MONTH_DAYS`** · `src/frontend/lib/domain/schedules.ts:38` · constant · ×1 files · ×1 uses

```ts
export const MONTH_DAYS
```

The days every month has: cron skips the months without a 29th, 30th or 31st.

<a id="interface-ScheduleDraft"></a>

**`ScheduleDraft`** · `src/frontend/lib/domain/schedules.ts:14-28` · interface · ×1 files · ×4 uses

```ts
export interface ScheduleDraft
```

What the form holds; only the fields of its `frequency` count.

<a id="interface-browserTimezone"></a>

**`browserTimezone`** · `src/frontend/lib/domain/schedules.ts:42` · constant · ×1 files · ×1 uses

```ts
export const browserTimezone
```

<a id="interface-dayAndTime"></a>

**`dayAndTime`** · `src/frontend/lib/domain/schedules.ts:92-102` · function · ×1 files · ×4 uses

```ts
export function dayAndTime(iso: string, now: number): string
```

`Today 08:00`, `Tomorrow 08:00`, `Mon 08:00` within six days, else `12 May 08:00`, on this browser's clocks.

<a id="interface-draftOf"></a>

**`draftOf`** · `src/frontend/lib/domain/schedules.ts:55-73` · function · ×1 files · ×1 uses

```ts
export function draftOf(schedule: Schedule, now: number): ScheduleDraft
```

<a id="interface-newScheduleDraft"></a>

**`newScheduleDraft`** · `src/frontend/lib/domain/schedules.ts:49-53` · function · ×1 files · ×1 uses

```ts
export function newScheduleDraft(now: number): ScheduleDraft
```

<a id="interface-scheduleOf"></a>

**`scheduleOf`** · `src/frontend/lib/domain/schedules.ts:76-89` · function · ×1 files · ×1 uses

```ts
export function scheduleOf(draft: ScheduleDraft): Schedule | null
```

The schedule a draft stands for, null while a field it needs is empty.

<a id="interface-Schedule"></a>

**`Schedule`** · `src/frontend/lib/domain/schedules.ts:9` · type · ×0 files · ×0 uses

```ts
export type Schedule
```

<a id="interface-wallTime"></a>

**`wallTime`** · `src/frontend/lib/domain/schedules.ts:45-47` · function · ×0 files · ×0 uses

```ts
export function wallTime(iso: string | number, timezone: string): string
```

The time `iso` as `YYYY-MM-DDTHH:mm` on the clocks of `timezone`.
