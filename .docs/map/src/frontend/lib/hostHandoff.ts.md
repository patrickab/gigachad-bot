# `src/frontend/lib/hostHandoff.ts`

Hands a composer's content to another host's gigachad when the user switches hosts in it. It travels in the address's…

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../app/_components/AppShell.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../features/pi/HostPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handoffUrl`](#interface-handoffUrl) | function | ×2 | ×2 |  | `src/frontend/lib/hostHandoff.ts:12-14` |
| [`takeHostHandoff`](#interface-takeHostHandoff) | function | ×2 | ×2 | Read the hand-over and remove it from the address, so a reload does not repeat it. | `src/frontend/lib/hostHandoff.ts:23-27` |
| [`readHostHandoff`](#interface-readHostHandoff) | function | ×1 | ×1 |  | `src/frontend/lib/hostHandoff.ts:16-20` |
| [`HostHandoff`](#interface-HostHandoff) | interface | ×0 | ×0 |  | `src/frontend/lib/hostHandoff.ts:6-10` |

<a id="interface-handoffUrl"></a>

**`handoffUrl`** · `src/frontend/lib/hostHandoff.ts:12-14` · function · ×2 files · ×2 uses

```ts
export function handoffUrl(origin: string, { repo, text }: HostHandoff, page = "/"): string
```

<a id="interface-takeHostHandoff"></a>

**`takeHostHandoff`** · `src/frontend/lib/hostHandoff.ts:23-27` · function · ×2 files · ×2 uses

```ts
export function takeHostHandoff(): HostHandoff | null
```

Read the hand-over and remove it from the address, so a reload does not repeat it.

<a id="interface-readHostHandoff"></a>

**`readHostHandoff`** · `src/frontend/lib/hostHandoff.ts:16-20` · function · ×1 files · ×1 uses

```ts
export function readHostHandoff(): HostHandoff | null
```

<a id="interface-HostHandoff"></a>

**`HostHandoff`** · `src/frontend/lib/hostHandoff.ts:6-10` · interface · ×0 files · ×0 uses

```ts
export interface HostHandoff
```
