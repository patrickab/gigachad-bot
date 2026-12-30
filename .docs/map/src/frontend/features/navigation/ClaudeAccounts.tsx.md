# `src/frontend/features/navigation/ClaudeAccounts.tsx`

The Claude subscriptions in the usage display: switch, add, remove, set API keys and spend limit resets.

Pi bills one Claude account at a time; this list shows which, and lets the user change it. A banked reset is a stored credit that clears a usage limit.

Consumes:
- The data layer's Claude accounts and API keys, account switching and removal, and the provider usage reset
- The shared sign-in dialog (`claude:account`) for adding an account

Provides:
- The account list
- The reset buttons of the account in use, their outcome handed to the parent because the reset and its row may be gone by then

Invariants:
- A retry of an unconfirmed reset claim sends the same request id, as another id could spend a second reset

State:
- The request id of a claim in session storage per account and reset, removed once an answer other than `unavailable` arrives

Facts:
- Usage is read again after a failed claim too, as the reset may be spent all the same
- An account with an API key but no login is still listed, since the key goes on paying and must stay removable
- The account in use has no remove button

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/features/navigation/ClaudeApiKeyDialog.tsx`](ClaudeApiKeyDialog.tsx.md)
- [`src/frontend/features/navigation/formatReset.ts`](formatReset.ts.md)
- [`src/frontend/features/sign-in/SignInDialog.tsx`](../sign-in/SignInDialog.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/ProviderUsage.tsx`](ProviderUsage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ClaudeAccountMenu`](#interface-ClaudeAccountMenu) | function | ×1 | ×2 | `children` (the provider's name) with the account in use beside it, which opens the menu of accounts and banked resets.… | `src/frontend/features/navigation/ClaudeAccounts.tsx:164-207` |
| [`minutesUntil`](#interface-minutesUntil) | constant | ×1 | ×1 |  | `src/frontend/features/navigation/ClaudeAccounts.tsx:37` |

<a id="interface-ClaudeAccountMenu"></a>

**`ClaudeAccountMenu`** · `src/frontend/features/navigation/ClaudeAccounts.tsx:164-207` · function · ×1 files · ×2 uses

```tsx
export function ClaudeAccountMenu({ resets, children }: { resets: UsageReset[]; children: ReactNode })
```

`children` (the provider's name) with the account in use beside it, which opens the menu of accounts and banked resets. Its owner keeps the accounts and keys loaded.

<a id="interface-minutesUntil"></a>

**`minutesUntil`** · `src/frontend/features/navigation/ClaudeAccounts.tsx:37` · constant · ×1 files · ×1 uses

```tsx
export const minutesUntil
```
