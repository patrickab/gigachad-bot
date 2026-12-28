# `src/frontend/features/factory/panel/setup/setupValues.ts`

What a field of the setup form shows for the file's value, and what it sends when changed.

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
| [`FieldInput`](#interface-FieldInput) | type | ×1 | ×3 |  | `src/frontend/features/factory/panel/setup/setupValues.ts:5` |
| [`changeOf`](#interface-changeOf) | function | ×1 | ×1 | An emptied field takes its key out of the file, so its default holds again. | `src/frontend/features/factory/panel/setup/setupValues.ts:31-44` |
| [`fieldKey`](#interface-fieldKey) | constant | ×1 | ×5 |  | `src/frontend/features/factory/panel/setup/setupValues.ts:7` |
| [`isTooComplex`](#interface-isTooComplex) | function | ×1 | ×1 | Whether a commands field holds a value that lines of text cannot show. | `src/frontend/features/factory/panel/setup/setupValues.ts:14-16` |
| [`shownInput`](#interface-shownInput) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/setupValues.ts:18-28` |
| [`valueAt`](#interface-valueAt) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/setupValues.ts:9-11` |

<a id="interface-FieldInput"></a>

**`FieldInput`** · `src/frontend/features/factory/panel/setup/setupValues.ts:5` · type · ×1 files · ×3 uses

```ts
export type FieldInput
```

<a id="interface-changeOf"></a>

**`changeOf`** · `src/frontend/features/factory/panel/setup/setupValues.ts:31-44` · function · ×1 files · ×1 uses

```ts
export function changeOf(field: ShownField, input: FieldInput): FormChange
```

An emptied field takes its key out of the file, so its default holds again.

<a id="interface-fieldKey"></a>

**`fieldKey`** · `src/frontend/features/factory/panel/setup/setupValues.ts:7` · constant · ×1 files · ×5 uses

```ts
export const fieldKey
```

<a id="interface-isTooComplex"></a>

**`isTooComplex`** · `src/frontend/features/factory/panel/setup/setupValues.ts:14-16` · function · ×1 files · ×1 uses

```ts
export function isTooComplex(field: ShownField, value: unknown): boolean
```

Whether a commands field holds a value that lines of text cannot show.

<a id="interface-shownInput"></a>

**`shownInput`** · `src/frontend/features/factory/panel/setup/setupValues.ts:18-28` · function · ×1 files · ×1 uses

```ts
export function shownInput(form: ConfigForm, field: ShownField): FieldInput
```

<a id="interface-valueAt"></a>

**`valueAt`** · `src/frontend/features/factory/panel/setup/setupValues.ts:9-11` · function · ×1 files · ×1 uses

```ts
export function valueAt(form: ConfigForm, path: readonly string[]): unknown
```
