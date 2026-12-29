# `src/frontend/features/sign-in/loginsResource.ts`

Holds the list of sign-ins that all views share, one list per kind of login.

Consumes:
- The backend's login list for one kind, wrapped as shared resources

Provides:
- The resource of a kind, or of the kind a login id belongs to: the part before its first colon

Invariants:
- No event announces a sign-in or sign-out, so whoever does one has to refresh the kind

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
| [`loginsResourceFor`](#interface-loginsResourceFor) | constant | ×2 | ×2 | `provider:anthropic` is one of the kind `provider`. | `src/frontend/features/sign-in/loginsResource.ts:7` |
| [`loginsResource`](#interface-loginsResource) | constant | ×1 | ×1 |  | `src/frontend/features/sign-in/loginsResource.ts:4` |

<a id="interface-loginsResourceFor"></a>

**`loginsResourceFor`** · `src/frontend/features/sign-in/loginsResource.ts:7` · constant · ×2 files · ×2 uses

```ts
export const loginsResourceFor
```

`provider:anthropic` is one of the kind `provider`.

<a id="interface-loginsResource"></a>

**`loginsResource`** · `src/frontend/features/sign-in/loginsResource.ts:4` · constant · ×1 files · ×1 uses

```ts
export const loginsResource
```
