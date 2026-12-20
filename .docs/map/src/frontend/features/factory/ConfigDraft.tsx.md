# `src/frontend/features/factory/ConfigDraft.tsx`

Editable generated `factory.yaml` of a repository without one, saved uncommitted into the checkout.

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/factory/styles.ts`](styles.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](FactoryBoard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConfigDraft`](#interface-ConfigDraft) | function | ×1 | ×1 | The generated `factory.yaml` of a repo that has none, editable. Save writes it uncommitted into the checkout… | `src/frontend/features/factory/ConfigDraft.tsx:11-36` |

<a id="interface-ConfigDraft"></a>

**`ConfigDraft`** · `src/frontend/features/factory/ConfigDraft.tsx:11-36` · function · ×1 files · ×1 uses

```tsx
export function ConfigDraft({ repo, draft, onSaved }: { repo: string; draft: string; onSaved: (text: string) => void })
```

The generated `factory.yaml` of a repo that has none, editable. Save writes it uncommitted into the checkout (`config.write`).
