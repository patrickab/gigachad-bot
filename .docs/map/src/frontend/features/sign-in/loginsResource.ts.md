# `src/frontend/features/sign-in/loginsResource.ts`

The logins as every view shares them, one resource per kind. No event announces a change: views read again as they…

## Directory

- [`src/frontend/features/sign-in/`](../sign-in.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../settings/ModelSettingsPanel.tsx.md)
- [`src/frontend/features/sign-in/SignInControl.tsx`](SignInControl.tsx.md)
- [`src/frontend/features/sign-in/SignInDialog.tsx`](SignInDialog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loginsBeside`](#interface-loginsBeside) | constant | ×2 | ×2 | The logins of the kind `login` belongs to: `provider:anthropic` is one of `provider`. | `src/frontend/features/sign-in/loginsResource.ts:8` |
| [`loginsResource`](#interface-loginsResource) | constant | ×1 | ×1 |  | `src/frontend/features/sign-in/loginsResource.ts:5` |

<a id="interface-loginsBeside"></a>

**`loginsBeside`** · `src/frontend/features/sign-in/loginsResource.ts:8` · constant · ×2 files · ×2 uses

```ts
export const loginsBeside
```

The logins of the kind `login` belongs to: `provider:anthropic` is one of `provider`.

<a id="interface-loginsResource"></a>

**`loginsResource`** · `src/frontend/features/sign-in/loginsResource.ts:5` · constant · ×1 files · ×1 uses

```ts
export const loginsResource
```
