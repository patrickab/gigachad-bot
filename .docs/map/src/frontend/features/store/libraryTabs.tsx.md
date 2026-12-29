# `src/frontend/features/store/libraryTabs.tsx`

Defines the store's Agents, Skills and Connectors tabs and their source filters.

Consumes:
- The backend's paged item search by kind, source and query
- The shared library detail view and the add-connector control

Provides:
- The three tab definitions, which differ in kind and filters

Facts:
- The source filters are listed here by catalogue id, so a new catalogue needs a line to be filterable
- The first filter sends no source, so a new catalogue shows there by itself
- The MCP registry is chosen on its own and marked as not curated

## Directory

- [`src/frontend/features/store/`](../store.md)

## Imports

- [`src/frontend/features/store/AddConnector.tsx`](AddConnector.tsx.md)
- [`src/frontend/features/store/LibraryDetail.tsx`](LibraryDetail.tsx.md)
- [`src/frontend/features/store/defineStoreTab.ts`](defineStoreTab.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/store/storeTabs.ts`](storeTabs.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AGENTS_TAB`](#interface-AGENTS_TAB) | constant | ×1 | ×1 |  | `src/frontend/features/store/libraryTabs.tsx:24-36` |
| [`CONNECTORS_TAB`](#interface-CONNECTORS_TAB) | constant | ×1 | ×1 |  | `src/frontend/features/store/libraryTabs.tsx:50-60` |
| [`SKILLS_TAB`](#interface-SKILLS_TAB) | constant | ×1 | ×1 |  | `src/frontend/features/store/libraryTabs.tsx:38-48` |

<a id="interface-AGENTS_TAB"></a>

**`AGENTS_TAB`** · `src/frontend/features/store/libraryTabs.tsx:24-36` · constant · ×1 files · ×1 uses

```tsx
export const AGENTS_TAB
```

<a id="interface-CONNECTORS_TAB"></a>

**`CONNECTORS_TAB`** · `src/frontend/features/store/libraryTabs.tsx:50-60` · constant · ×1 files · ×1 uses

```tsx
export const CONNECTORS_TAB
```

<a id="interface-SKILLS_TAB"></a>

**`SKILLS_TAB`** · `src/frontend/features/store/libraryTabs.tsx:38-48` · constant · ×1 files · ×1 uses

```tsx
export const SKILLS_TAB
```
