# `src/frontend/features/navigation/ClaudeApiKeyDialog.tsx`

Dialog to enter, replace or remove a Claude account's API key with its monthly credit and renewal day.

The dialog tells the user that the key's credits are spent once every Claude subscription is used up.

Consumes:
- The data layer's save and removal of a Claude API key and the stored key's ending, credit and renewal day

Provides:
- Changing an account's API key; it closes only after a successful change and a re-read of the keys

Facts:
- The stored key never comes back, only its ending
- Saving needs the key typed again, also to change just the credit or the renewal day

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Field.tsx`](../../components/ui/Field.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/controlClasses.ts`](../../components/ui/controlClasses.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/navigation/ClaudeAccounts.tsx`](ClaudeAccounts.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ClaudeApiKeyDialog`](#interface-ClaudeApiKeyDialog) | function | ×1 | ×1 |  | `src/frontend/features/navigation/ClaudeApiKeyDialog.tsx:13-62` |

<a id="interface-ClaudeApiKeyDialog"></a>

**`ClaudeApiKeyDialog`** · `src/frontend/features/navigation/ClaudeApiKeyDialog.tsx:13-62` · function · ×1 files · ×1 uses

```tsx
export function ClaudeApiKeyDialog({ account, stored, onClose }: { account: string; stored: ApiCredit | undefined; onClose: () => void })
```
