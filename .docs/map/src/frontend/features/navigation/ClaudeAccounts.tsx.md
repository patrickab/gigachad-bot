# `src/frontend/features/navigation/ClaudeAccounts.tsx`

The Claude subscriptions of the usage section: a list of which one Pi uses (and so is billed), switching to another,…

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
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
| [`ClaudeAccounts`](#interface-ClaudeAccounts) | function | ×1 | ×1 | The accounts below Anthropic's name, on one left edge with it and the limits. | `src/frontend/features/navigation/ClaudeAccounts.tsx:95-140` |
| [`ClaudeResets`](#interface-ClaudeResets) | function | ×1 | ×1 |  | `src/frontend/features/navigation/ClaudeAccounts.tsx:80-87` |
| [`ResetOutcome`](#interface-ResetOutcome) | type | ×1 | ×1 | What a redemption came to, or why it failed: shown by the parent, which outlives the grant and the expanded row. | `src/frontend/features/navigation/ClaudeAccounts.tsx:31` |

<a id="interface-ClaudeAccounts"></a>

**`ClaudeAccounts`** · `src/frontend/features/navigation/ClaudeAccounts.tsx:95-140` · function · ×1 files · ×1 uses

```tsx
export function ClaudeAccounts()
```

The accounts below Anthropic's name, on one left edge with it and the limits.

<a id="interface-ClaudeResets"></a>

**`ClaudeResets`** · `src/frontend/features/navigation/ClaudeAccounts.tsx:80-87` · function · ×1 files · ×1 uses

```tsx
export function ClaudeResets({ resets, onOutcome }: { resets: UsageReset[]; onOutcome: (outcome?: ResetOutcome) => void })
```

<a id="interface-ResetOutcome"></a>

**`ResetOutcome`** · `src/frontend/features/navigation/ClaudeAccounts.tsx:31` · type · ×1 files · ×1 uses

```tsx
export type ResetOutcome
```

What a redemption came to, or why it failed: shown by the parent, which outlives the grant and the expanded row.
