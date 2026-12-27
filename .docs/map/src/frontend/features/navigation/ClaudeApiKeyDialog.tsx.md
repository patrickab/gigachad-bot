# `src/frontend/features/navigation/ClaudeApiKeyDialog.tsx`

The API key of one Claude account: entering, replacing and removing it. The stored key itself never comes back.

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Field.tsx`](../../components/ui/Field.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/controlClasses.ts`](../../components/ui/controlClasses.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/ClaudeAccounts.tsx`](ClaudeAccounts.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ClaudeApiKeyDialog`](#interface-ClaudeApiKeyDialog) | function | ×1 | ×1 | `stored`: the account's present key, undefined without one. | `src/frontend/features/navigation/ClaudeApiKeyDialog.tsx:14-72` |

<a id="interface-ClaudeApiKeyDialog"></a>

**`ClaudeApiKeyDialog`** · `src/frontend/features/navigation/ClaudeApiKeyDialog.tsx:14-72` · function · ×1 files · ×1 uses

```tsx
export function ClaudeApiKeyDialog({ account, stored, onClose }: { account: string; stored: ApiCredit | undefined; onClose: () => void })
```

`stored`: the account's present key, undefined without one.
