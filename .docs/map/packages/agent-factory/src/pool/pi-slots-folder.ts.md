# `packages/agent-factory/src/pool/pi-slots-folder.ts`

The folder side of the pi-slot pool (`pi-slots.ts` calls it while it holds the slot's lease).

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](../base/dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](pi-slots.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](../wave/gates-prove.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SlotDependencies`](#interface-SlotDependencies) | type | ×4 | ×10 | The cross-repository dependencies a slot folder links, as shared checkouts of the plan `plan` (its name). | `packages/agent-factory/src/pool/pi-slots-folder.ts:28` |
| [`refreshSlotPackages`](#interface-refreshSlotPackages) | function | ×3 | ×4 | Reinstalls the packages of the pi-slot folder `dir` whose lockfile differs from what its node_modules match; the… | `packages/agent-factory/src/pool/pi-slots-folder.ts:59-66` |
| [`SlotCheckout`](#interface-SlotCheckout) | type | ×2 | ×4 |  | `packages/agent-factory/src/pool/pi-slots-folder.ts:26` |
| [`prepareSlotFolder`](#interface-prepareSlotFolder) | function | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slots-folder.ts:41-56` |
| [`removeSlotFolder`](#interface-removeSlotFolder) | function | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slots-folder.ts:68-74` |

<a id="interface-SlotDependencies"></a>

**`SlotDependencies`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:28` · type · ×4 files · ×10 uses

```ts
export type SlotDependencies
```

The cross-repository dependencies a slot folder links, as shared checkouts of the plan `plan` (its name).

<a id="interface-refreshSlotPackages"></a>

**`refreshSlotPackages`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:59-66` · function · ×3 files · ×4 uses

```ts
export async function refreshSlotPackages(dir: string): Promise<string[]>
```

Reinstalls the packages of the pi-slot folder `dir` whose lockfile differs from what its node_modules match; the package directories reinstalled (relative, "." the root).

<a id="interface-SlotCheckout"></a>

**`SlotCheckout`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:26` · type · ×2 files · ×4 uses

```ts
export type SlotCheckout
```

<a id="interface-prepareSlotFolder"></a>

**`prepareSlotFolder`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:41-56` · function · ×1 files · ×1 uses

```ts
export async function prepareSlotFolder(repo: string, dir: string, checkout: SlotCheckout, dependencies?: SlotDependencies): Promise<void>
```

<a id="interface-removeSlotFolder"></a>

**`removeSlotFolder`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:68-74` · function · ×1 files · ×1 uses

```ts
export async function removeSlotFolder(repo: string, dir: string): Promise<void>
```
