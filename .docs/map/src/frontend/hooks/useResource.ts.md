# `src/frontend/hooks/useResource.ts`

React hooks that subscribe components to shared backend data and trigger its first load

The data layer keeps shared data such as lists in resources outside React. These hooks connect components to them, so many consumers share one read and one live value, and decide how a failed first load is shown.

Consumes:
- The data layer's resources and resource families, which hold the value and notify subscribers
- The startup read mechanism, which limits a labelled read's time, repeats its first failure once by itself and shows the next one in a shared banner with retry

Provides:
- Load-once access: one read serves every consumer while the value is missing
- Load-on-mount access: every mount reads again and gets its own error text and retry
- Several members of a family as one value that keeps its identity while no member changed

Invariants:
- A first read waits until the change feed holds its position, so no later change is missed
- The family snapshot must stay the same object while nothing changed, as the subscription compares by identity

Facts:
- A null label means a quiet read: its failure shows nowhere, and it is read again when stale data is revalidated, the hook is enabled again or another consumer mounts
- The on-mount variant skips the wait for the change feed
- Family members that are not loaded are absent from the result, not present as undefined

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
- [`src/frontend/features/chat/useEnabledTools.ts`](../features/chat/useEnabledTools.ts.md)
- [`src/frontend/features/chat/useFilePicker.ts`](../features/chat/useFilePicker.ts.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/editor/InsertVisual.tsx`](../features/editor/InsertVisual.tsx.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](../features/editor/architecture/useArchitectureView.ts.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](../features/mobile/canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../features/mobile/chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/files/DiskFileScreen.tsx`](../features/mobile/files/DiskFileScreen.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](../features/mobile/workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/navigation/ClaudeAccounts.tsx`](../features/navigation/ClaudeAccounts.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/pi/AgentPicker.tsx`](../features/pi/AgentPicker.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../features/pi/HostPicker.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../features/pi/RepoWiki.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../features/settings/ModelSettingsPanel.tsx.md)
- [`src/frontend/features/settings/ReasoningSelector.tsx`](../features/settings/ReasoningSelector.tsx.md)
- [`src/frontend/features/sign-in/SignInControl.tsx`](../features/sign-in/SignInControl.tsx.md)
- [`src/frontend/features/sign-in/SignInDialog.tsx`](../features/sign-in/SignInDialog.tsx.md)
- [`src/frontend/features/store/LibraryDetail.tsx`](../features/store/LibraryDetail.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../features/threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](../features/threads/threadLists.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../features/threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadUsage.ts`](../features/threads/threadUsage.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../features/threads/threadWorkspace.ts.md)
- [`src/frontend/hooks/usePreviewModels.ts`](usePreviewModels.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useResourceOnMount`](#interface-useResourceOnMount) | function | ×19 | ×31 | `resource`'s value, loaded on every mount even when held; `error` is that load's failure, cleared once a load succeeds,… | `src/frontend/hooks/useResource.ts:51-70` |
| [`useResource`](#interface-useResource) | function | ×18 | ×21 | `resource`'s value, undefined until loaded. Loads while `enabled` and still unloaded. | `src/frontend/hooks/useResource.ts:46-48` |
| [`useResourceFamily`](#interface-useResourceFamily) | function | ×4 | ×4 | Values of `family`'s members under `keys`, the loaded ones only, the same object while none changed. Loads while… | `src/frontend/hooks/useResource.ts:95-101` |
| [`useResourceState`](#interface-useResourceState) | function | ×3 | ×3 | `resource`'s value, undefined until loaded, and why its first read failed. Loads while `enabled` and still unloaded. | `src/frontend/hooks/useResource.ts:39-43` |

<a id="interface-useResourceOnMount"></a>

**`useResourceOnMount`** · `src/frontend/hooks/useResource.ts:51-70` · function · ×19 files · ×31 uses

```ts
export function useResourceOnMount<T>(resource: Resource<T>): { value: T | undefined; error: string | null; retry: () => void }
```

`resource`'s value, loaded on every mount even when held; `error` is that load's failure, cleared once a load succeeds, `retry` loads again.

<a id="interface-useResource"></a>

**`useResource`** · `src/frontend/hooks/useResource.ts:46-48` · function · ×18 files · ×21 uses

```ts
export function useResource<T>(label: string | null, resource: Resource<T>, enabled = true): T | undefined
```

`resource`'s value, undefined until loaded. Loads while `enabled` and still unloaded.

<a id="interface-useResourceFamily"></a>

**`useResourceFamily`** · `src/frontend/hooks/useResource.ts:95-101` · function · ×4 files · ×4 uses

```ts
export function useResourceFamily<T>(label: string | null, family: ResourceFamily<T>, keys: readonly string[], enabled = true): Readonly<Record<string, T>>
```

Values of `family`'s members under `keys`, the loaded ones only, the same object while none changed. Loads while `enabled` and one is unloaded.

<a id="interface-useResourceState"></a>

**`useResourceState`** · `src/frontend/hooks/useResource.ts:39-43` · function · ×3 files · ×3 uses

```ts
export function useResourceState<T>(label: string | null, resource: Resource<T>, enabled = true): { value: T | undefined; error: string | null }
```

`resource`'s value, undefined until loaded, and why its first read failed. Loads while `enabled` and still unloaded.
