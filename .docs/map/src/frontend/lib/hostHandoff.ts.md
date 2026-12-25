# `src/frontend/lib/hostHandoff.ts`

The hand-over of a composer from one host's gigachad to another's, when the user switches hosts in it.

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../app/_components/AppShell.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../features/pi/HostPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handoffUrl`](#interface-handoffUrl) | function | ×2 | ×2 | The address that opens `page` of the gigachad at `origin` with `handoff`. | `src/frontend/lib/hostHandoff.ts:15-17` |
| [`takeHostHandoff`](#interface-takeHostHandoff) | function | ×2 | ×2 | Read the hand-over and remove it from the address, so a reload does not repeat it. | `src/frontend/lib/hostHandoff.ts:27-31` |
| [`readHostHandoff`](#interface-readHostHandoff) | function | ×1 | ×1 | The hand-over in this page's address, null without one. | `src/frontend/lib/hostHandoff.ts:20-24` |
| [`HostHandoff`](#interface-HostHandoff) | interface | ×0 | ×0 |  | `src/frontend/lib/hostHandoff.ts:8-12` |

<a id="interface-handoffUrl"></a>

**`handoffUrl`** · `src/frontend/lib/hostHandoff.ts:15-17` · function · ×2 files · ×2 uses

```ts
export function handoffUrl(origin: string, { repo, text }: HostHandoff, page = "/"): string
```

The address that opens `page` of the gigachad at `origin` with `handoff`.

<a id="interface-takeHostHandoff"></a>

**`takeHostHandoff`** · `src/frontend/lib/hostHandoff.ts:27-31` · function · ×2 files · ×2 uses

```ts
export function takeHostHandoff(): HostHandoff | null
```

Read the hand-over and remove it from the address, so a reload does not repeat it.

<a id="interface-readHostHandoff"></a>

**`readHostHandoff`** · `src/frontend/lib/hostHandoff.ts:20-24` · function · ×1 files · ×1 uses

```ts
export function readHostHandoff(): HostHandoff | null
```

The hand-over in this page's address, null without one.

<a id="interface-HostHandoff"></a>

**`HostHandoff`** · `src/frontend/lib/hostHandoff.ts:8-12` · interface · ×0 files · ×0 uses

```ts
export interface HostHandoff
```
