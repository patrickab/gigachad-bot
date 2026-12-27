# `src/frontend/features/factory/panel/setup/setupValues.ts`

The setup form's values: what a field shows for the file's value and what it sends when changed.

## Directory

- [`src/frontend/features/factory/panel/setup/`](../setup.md)

## Imports

- [`src/frontend/features/factory/panel/setup/commandLines.ts`](commandLines.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/setup/FactorySetupForm.tsx`](FactorySetupForm.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FieldInput`](#interface-FieldInput) | type | ×1 | ×3 | What the user entered: text for typed fields, the value itself for switches and picks. | `src/frontend/features/factory/panel/setup/setupValues.ts:6` |
| [`changeOf`](#interface-changeOf) | function | ×1 | ×1 | The change `input` makes to the file; an emptied field takes its key out, so its default holds again. | `src/frontend/features/factory/panel/setup/setupValues.ts:32-45` |
| [`fieldKey`](#interface-fieldKey) | constant | ×1 | ×5 |  | `src/frontend/features/factory/panel/setup/setupValues.ts:8` |
| [`isTooComplex`](#interface-isTooComplex) | function | ×1 | ×1 | Commands a line cannot hold, or a hand-written value that is none, are left to the file. | `src/frontend/features/factory/panel/setup/setupValues.ts:15-17` |
| [`shownInput`](#interface-shownInput) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/setupValues.ts:19-29` |
| [`valueAt`](#interface-valueAt) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/setupValues.ts:10-12` |

<a id="interface-FieldInput"></a>

**`FieldInput`** · `src/frontend/features/factory/panel/setup/setupValues.ts:6` · type · ×1 files · ×3 uses

```ts
export type FieldInput
```

What the user entered: text for typed fields, the value itself for switches and picks.

<a id="interface-changeOf"></a>

**`changeOf`** · `src/frontend/features/factory/panel/setup/setupValues.ts:32-45` · function · ×1 files · ×1 uses

```ts
export function changeOf(field: ShownField, input: FieldInput): FormChange
```

The change `input` makes to the file; an emptied field takes its key out, so its default holds again.

<a id="interface-fieldKey"></a>

**`fieldKey`** · `src/frontend/features/factory/panel/setup/setupValues.ts:8` · constant · ×1 files · ×5 uses

```ts
export const fieldKey
```

<a id="interface-isTooComplex"></a>

**`isTooComplex`** · `src/frontend/features/factory/panel/setup/setupValues.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function isTooComplex(field: ShownField, value: unknown): boolean
```

Commands a line cannot hold, or a hand-written value that is none, are left to the file.

<a id="interface-shownInput"></a>

**`shownInput`** · `src/frontend/features/factory/panel/setup/setupValues.ts:19-29` · function · ×1 files · ×1 uses

```ts
export function shownInput(form: ConfigForm, field: ShownField): FieldInput
```

<a id="interface-valueAt"></a>

**`valueAt`** · `src/frontend/features/factory/panel/setup/setupValues.ts:10-12` · function · ×1 files · ×1 uses

```ts
export function valueAt(form: ConfigForm, path: readonly string[]): unknown
```
