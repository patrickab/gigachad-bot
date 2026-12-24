# `src/frontend/features/navigation/useArchivedDirectories.ts`

Remembers which code folders the user archived out of the sidebar, on this device.

Archiving a folder only hides its row; the folder and its mount stay as they are. Project archiving is separate and goes through the project context.

Consumes:
- Stored JSON that is filtered to strings, so malformed data reads as nothing archived

Provides:
- The set of archived directory paths and a way to add or remove one

State:
- Paths under the storage key `archived_code_directories`, per device and shared across tabs

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/hooks/useStoredJson.ts`](../../hooks/useStoredJson.ts.md)

## Imported by

- [`src/frontend/features/navigation/useCodeMounts.ts`](useCodeMounts.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useArchivedDirectories`](#interface-useArchivedDirectories) | function | ×1 | ×1 | Directories of the Code section archived on this device, shared across tabs. | `src/frontend/features/navigation/useArchivedDirectories.ts:11-19` |

<a id="interface-useArchivedDirectories"></a>

**`useArchivedDirectories`** · `src/frontend/features/navigation/useArchivedDirectories.ts:11-19` · function · ×1 files · ×1 uses

```ts
export function useArchivedDirectories()
```

Directories of the Code section archived on this device, shared across tabs.
