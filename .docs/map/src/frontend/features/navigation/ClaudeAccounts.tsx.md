# `src/frontend/features/navigation/ClaudeAccounts.tsx`

The Claude subscriptions of the usage section: a list of which one Pi uses (and so is billed), switching to another,…

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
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
| [`ClaudeAccounts`](#interface-ClaudeAccounts) | function | ×1 | ×1 |  | `src/frontend/features/navigation/ClaudeAccounts.tsx:100-165` |
| [`ClaudeResets`](#interface-ClaudeResets) | function | ×1 | ×1 |  | `src/frontend/features/navigation/ClaudeAccounts.tsx:75-82` |
| [`ResetOutcome`](#interface-ResetOutcome) | type | ×1 | ×1 | What spending a reset came to, or why it failed. The parent shows it, as the reset and its row may be gone by then. | `src/frontend/features/navigation/ClaudeAccounts.tsx:30` |
| [`minutesUntil`](#interface-minutesUntil) | constant | ×1 | ×1 |  | `src/frontend/features/navigation/ClaudeAccounts.tsx:35` |

<a id="interface-ClaudeAccounts"></a>

**`ClaudeAccounts`** · `src/frontend/features/navigation/ClaudeAccounts.tsx:100-165` · function · ×1 files · ×1 uses

```tsx
export function ClaudeAccounts()
```

<a id="interface-ClaudeResets"></a>

**`ClaudeResets`** · `src/frontend/features/navigation/ClaudeAccounts.tsx:75-82` · function · ×1 files · ×1 uses

```tsx
export function ClaudeResets({ resets, onOutcome }: { resets: UsageReset[]; onOutcome: (outcome?: ResetOutcome) => void })
```

<a id="interface-ResetOutcome"></a>

**`ResetOutcome`** · `src/frontend/features/navigation/ClaudeAccounts.tsx:30` · type · ×1 files · ×1 uses

```tsx
export type ResetOutcome
```

What spending a reset came to, or why it failed. The parent shows it, as the reset and its row may be gone by then.

<a id="interface-minutesUntil"></a>

**`minutesUntil`** · `src/frontend/features/navigation/ClaudeAccounts.tsx:35` · constant · ×1 files · ×1 uses

```tsx
export const minutesUntil
```
