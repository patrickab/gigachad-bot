# `src/frontend/lib/hostHandoff.ts`

The hand-over of a composer from one host's gigachad to another's, when the user switches hosts in it.

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../app/_components/AppShell.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../features/pi/HostPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handoffUrl`](#interface-handoffUrl) | function | ×1 | ×1 | The address that opens the gigachad at `origin` with `handoff`. | `src/frontend/lib/hostHandoff.ts:14-16` |
| [`takeHostHandoff`](#interface-takeHostHandoff) | function | ×1 | ×1 | The hand-over this page was opened with, null without one. It is removed from the address, so a reload does not repeat… | `src/frontend/lib/hostHandoff.ts:19-24` |
| [`HostHandoff`](#interface-HostHandoff) | interface | ×0 | ×0 |  | `src/frontend/lib/hostHandoff.ts:7-11` |

<a id="interface-handoffUrl"></a>

**`handoffUrl`** · `src/frontend/lib/hostHandoff.ts:14-16` · function · ×1 files · ×1 uses

```ts
export function handoffUrl(origin: string, { repo, text }: HostHandoff): string
```

The address that opens the gigachad at `origin` with `handoff`.

<a id="interface-takeHostHandoff"></a>

**`takeHostHandoff`** · `src/frontend/lib/hostHandoff.ts:19-24` · function · ×1 files · ×1 uses

```ts
export function takeHostHandoff(): HostHandoff | null
```

The hand-over this page was opened with, null without one. It is removed from the address, so a reload does not repeat it.

<a id="interface-HostHandoff"></a>

**`HostHandoff`** · `src/frontend/lib/hostHandoff.ts:7-11` · interface · ×0 files · ×0 uses

```ts
export interface HostHandoff
```
