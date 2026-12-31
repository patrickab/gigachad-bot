# `src/frontend/lib/client/api/vaultAccess.ts`

What agents may use of the owner's password managers, for logins with host access. Only references travel, never a…

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`VaultAccessEntry`](#interface-VaultAccessEntry) | type | ×1 | ×2 |  | `src/frontend/lib/client/api/vaultAccess.ts:5` |
| [`fetchVaultAccess`](#interface-fetchVaultAccess) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/vaultAccess.ts:7-9` |
| [`removeVaultAccess`](#interface-removeVaultAccess) | function | ×1 | ×2 | Take the entry from agents on every host; the password manager keeps its item. | `src/frontend/lib/client/api/vaultAccess.ts:20-22` |
| [`saveAllowedSecret`](#interface-saveAllowedSecret) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/vaultAccess.ts:11-13` |
| [`savePasskeyAccess`](#interface-savePasskeyAccess) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/vaultAccess.ts:15-17` |

<a id="interface-VaultAccessEntry"></a>

**`VaultAccessEntry`** · `src/frontend/lib/client/api/vaultAccess.ts:5` · type · ×1 files · ×2 uses

```ts
export type VaultAccessEntry
```

<a id="interface-fetchVaultAccess"></a>

**`fetchVaultAccess`** · `src/frontend/lib/client/api/vaultAccess.ts:7-9` · function · ×1 files · ×2 uses

```ts
export function fetchVaultAccess(): Promise<VaultAccessEntry[]>
```

<a id="interface-removeVaultAccess"></a>

**`removeVaultAccess`** · `src/frontend/lib/client/api/vaultAccess.ts:20-22` · function · ×1 files · ×2 uses

```ts
export function removeVaultAccess({ kind, name }: VaultAccessEntry): Promise<void>
```

Take the entry from agents on every host; the password manager keeps its item.

<a id="interface-saveAllowedSecret"></a>

**`saveAllowedSecret`** · `src/frontend/lib/client/api/vaultAccess.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function saveAllowedSecret(name: string, reference: string): Promise<void>
```

<a id="interface-savePasskeyAccess"></a>

**`savePasskeyAccess`** · `src/frontend/lib/client/api/vaultAccess.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function savePasskeyAccess(site: string, isAlwaysAllowed: boolean): Promise<void>
```
