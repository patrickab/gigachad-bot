# `src/frontend/hooks/useResource.ts`

The one module binding shared client resources to components: load-once (startup or quiet) and load-on-mount reads.

Load-once hooks read a resource only while it is unloaded: a label makes it a startup read through useStartupRead (shared banner, retry, 15 s bound); a null label reads quietly after syncCursorReady and retries by retryWhenStale, never reporting an error. The load-on-mount hook reads again on every mount even over a held value, aborts on unmount, answers the failure's text and offers a retry.

Consumes:
- useStartupRead from contexts/StartupReadContext
- syncCursorReady, retryWhenStale, Resource, ResourceFamily from @/lib/client
- describeError from @/lib/utils

Provides:
- useResource(label, resource, enabled?) -> value | undefined (load once)
- useResourceState(label, resource, enabled?) -> {value, error} (load once)
- useResourceFamily(label, family, keys, enabled?) (load once)
- useResourceOnMount(resource) -> {value, error, retry}: loads on every mount and on retry(); error is the describeError text, cleared on a successful load or any new value of the resource

Invariants:
- useResourceOnMount sets no state from its load after unmount (checks its aborted signal on both settle paths)
- Tests that vi.mock this module must also export useResourceOnMount, else trees using thread/session/mobile list hooks throw

Facts:
- useResourceOnMount serves features/threads (thread lists, usage, workspace, session rows), usePiSidebar and the phone canvas, chat and workbench lists

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/contexts/StartupReadContext.tsx`](../contexts/StartupReadContext.tsx.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppSidebar.tsx`](../app/_components/AppSidebar.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/chat/ContextUsage.tsx`](../features/chat/ContextUsage.tsx.md)
- [`src/frontend/features/chat/useChatConfig.ts`](../features/chat/useChatConfig.ts.md)
- [`src/frontend/features/chat/useFilePicker.ts`](../features/chat/useFilePicker.ts.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](../features/editor/architecture/useArchitectureView.ts.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](../features/mobile/canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../features/mobile/chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](../features/mobile/workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../features/pi/RepoWiki.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../features/pi/usePiSidebar.tsx.md)
- [`src/frontend/features/settings/ReasoningSelector.tsx`](../features/settings/ReasoningSelector.tsx.md)
- [`src/frontend/features/threads/threadLists.ts`](../features/threads/threadLists.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../features/threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadUsage.ts`](../features/threads/threadUsage.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../features/threads/threadWorkspace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useResource`](#interface-useResource) | function | ×15 | ×17 | `resource`'s value, undefined until loaded. Loads while `enabled` and still unloaded. | `src/frontend/hooks/useResource.ts:46-48` |
| [`useResourceOnMount`](#interface-useResourceOnMount) | function | ×8 | ×13 | `resource`'s value, loaded on every mount even when held; `error` is that load's failure, cleared once a load succeeds,… | `src/frontend/hooks/useResource.ts:51-70` |
| [`useResourceFamily`](#interface-useResourceFamily) | function | ×3 | ×3 | Values of `family`'s members under `keys`, the loaded ones only, the same object while none changed. Loads while… | `src/frontend/hooks/useResource.ts:95-101` |
| [`useResourceState`](#interface-useResourceState) | function | ×2 | ×2 | `resource`'s value, undefined until loaded, and why its first read failed. Loads while `enabled` and still unloaded. | `src/frontend/hooks/useResource.ts:39-43` |

<a id="interface-useResource"></a>

**`useResource`** · `src/frontend/hooks/useResource.ts:46-48` · function · ×15 files · ×17 uses

```ts
export function useResource<T>(label: string | null, resource: Resource<T>, enabled = true): T | undefined
```

`resource`'s value, undefined until loaded. Loads while `enabled` and still unloaded.

<a id="interface-useResourceOnMount"></a>

**`useResourceOnMount`** · `src/frontend/hooks/useResource.ts:51-70` · function · ×8 files · ×13 uses

```ts
export function useResourceOnMount<T>(resource: Resource<T>): { value: T | undefined; error: string | null; retry: () => void }
```

`resource`'s value, loaded on every mount even when held; `error` is that load's failure, cleared once a load succeeds, `retry` loads again.

<a id="interface-useResourceFamily"></a>

**`useResourceFamily`** · `src/frontend/hooks/useResource.ts:95-101` · function · ×3 files · ×3 uses

```ts
export function useResourceFamily<T>(label: string | null, family: ResourceFamily<T>, keys: readonly string[], enabled = true): Readonly<Record<string, T>>
```

Values of `family`'s members under `keys`, the loaded ones only, the same object while none changed. Loads while `enabled` and one is unloaded.

<a id="interface-useResourceState"></a>

**`useResourceState`** · `src/frontend/hooks/useResource.ts:39-43` · function · ×2 files · ×2 uses

```ts
export function useResourceState<T>(label: string | null, resource: Resource<T>, enabled = true): { value: T | undefined; error: string | null }
```

`resource`'s value, undefined until loaded, and why its first read failed. Loads while `enabled` and still unloaded.
