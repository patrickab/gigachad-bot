# `src/frontend/features/factory/ConfigDraft.tsx`

Editor for the generated factory.yaml of a repository that does not have one yet

The board shows this in place of its columns while a repository lacks `factory.yaml`, the file that configures the factory for it. The user reviews the generated draft and saves it, after which the board offers to start tasks; the factory refuses a start until the file is committed on the target branch.

Consumes:
- Generated draft text from the board's `config.get` answer
- Factory command `config.write`

Provides:
- Hands the saved text back so the board can switch to its columns without another read

Facts:
- Saving writes the file into the checkout uncommitted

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
