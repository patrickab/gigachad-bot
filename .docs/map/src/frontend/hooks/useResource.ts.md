# `src/frontend/hooks/useResource.ts`

React hooks that subscribe components to shared backend data and trigger its reads

The data layer keeps shared data such as lists in resources outside React. These hooks connect components to them, so many consumers share one read and one live value; which hook a caller picks decides when it is read and how a failure is shown.

Consumes:
- The data layer's resources and resource families, which hold the value and notify subscribers
- The startup read mechanism, which shows a labelled read's failure in a shared banner with retry and limits its time
- Whether the view's reads are due, for the load-on-mount hook

Provides:
- Load-once access while the value is missing, as separate hooks for labelled startup reads and for quiet reads
- The `State` variants also say why a single value could not be read; of the family hooks only the quiet `State` one does, by key
- Load-on-mount access: every mount reads again and gets its own error text and retry
- Access for a view that hears of changes itself: it loads nothing on its own, and its `readAgain` never rejects, reporting a failure beside the value read before
- Several members of a family as one value that keeps its identity while no member changed

Invariants:
- The first load-once read of the quiet kind waits until the change feed holds its head, so no later change is missed
- The family snapshot must stay the same object while nothing changed, as the subscription compares by identity

Facts:
- In a view held back until its first paint only the load-on-mount hook here waits; the startup and quiet reads start at once
- A failed quiet read reaches no banner: the value stays missing until the stale data is revalidated or the hook is enabled again
- The announced-change error is dropped once another value arrives; for a resource with an equality test, an equal answer read by someone else does not clear it
- A family member's error entry is not removed by a later successful load, so read it only for a member without a value
- The on-mount variant skips the wait for the change feed
- Family members that are not loaded are absent from the result, not present as undefined

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/contexts/FirstPaintContext.tsx`](../contexts/FirstPaintContext.tsx.md)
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
- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](../features/factory/panel/DecidedForYou.tsx.md)
- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](../features/factory/panel/FactoryDocs.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](../features/mobile/canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../features/mobile/chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/files/DiskFileScreen.tsx`](../features/mobile/files/DiskFileScreen.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../features/mobile/sessions/SessionsScreen.tsx.md)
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
- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](../features/pi/repo-map/RepoDocs.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../features/settings/ModelSettingsPanel.tsx.md)
- [`src/frontend/features/settings/ReasoningSelector.tsx`](../features/settings/ReasoningSelector.tsx.md)
- [`src/frontend/features/sign-in/SignInControl.tsx`](../features/sign-in/SignInControl.tsx.md)
- [`src/frontend/features/sign-in/SignInDialog.tsx`](../features/sign-in/SignInDialog.tsx.md)
- [`src/frontend/features/store/LibraryDetail.tsx`](../features/store/LibraryDetail.tsx.md)
- [`src/frontend/features/threads/ThreadSubagents.tsx`](../features/threads/ThreadSubagents.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../features/threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](../features/threads/threadLists.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../features/threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadUsage.ts`](../features/threads/threadUsage.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../features/threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](../features/threads/useThreadSecrets.ts.md)
- [`src/frontend/features/threads/useThreadSubagents.ts`](../features/threads/useThreadSubagents.ts.md)
- [`src/frontend/hooks/usePreviewModels.ts`](usePreviewModels.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useResourceOnMount`](#interface-useResourceOnMount) | function | ×22 | ×34 | `resource`'s value, loaded on every mount even when held; `error` is that load's failure, cleared once a load succeeds,… | `src/frontend/hooks/useResource.ts:70-91` |
| [`useQuietResource`](#interface-useQuietResource) | function | ×14 | ×18 | The value of `useQuietResourceState`. | `src/frontend/hooks/useResource.ts:65-67` |
| [`useResource`](#interface-useResource) | function | ×8 | ×8 | `resource`'s value, undefined until loaded, by a startup read. Loads while `enabled` and still unloaded. | `src/frontend/hooks/useResource.ts:53-55` |
| [`useQuietResourceState`](#interface-useQuietResourceState) | function | ×3 | ×3 | `resource`'s value, undefined until loaded, by a quiet read, and why that read failed. Loads while `enabled` and still… | `src/frontend/hooks/useResource.ts:58-62` |
| [`useResourceState`](#interface-useResourceState) | function | ×3 | ×3 | `resource`'s value, undefined until loaded, and why its startup read failed. Loads while `enabled` and still unloaded. | `src/frontend/hooks/useResource.ts:46-50` |
| [`useAnnouncedResource`](#interface-useAnnouncedResource) | function | ×2 | ×2 | `resource`'s value for a view that hears of changes itself and then calls `readAgain`, which settles with the read and… | `src/frontend/hooks/useResource.ts:97-112` |
| [`useQuietResourceFamily`](#interface-useQuietResourceFamily) | function | ×2 | ×2 | The values of `useQuietResourceFamilyState`. | `src/frontend/hooks/useResource.ts:179-181` |
| [`useQuietResourceFamilyState`](#interface-useQuietResourceFamilyState) | function | ×1 | ×1 | Like `useResourceFamily`, loading by a quiet read. `errors` says by key why a member without a value could not be read. | `src/frontend/hooks/useResource.ts:169-176` |
| [`useResourceFamily`](#interface-useResourceFamily) | function | ×1 | ×1 | Loaded values of `family`'s members under `keys`, the same object while none changed. Loads by a startup read while one… | `src/frontend/hooks/useResource.ts:162-166` |

<a id="interface-useResourceOnMount"></a>

**`useResourceOnMount`** · `src/frontend/hooks/useResource.ts:70-91` · function · ×22 files · ×34 uses

```ts
export function useResourceOnMount<T>(resource: Resource<T>): { value: T | undefined; error: string | null; retry: () => void }
```

`resource`'s value, loaded on every mount even when held; `error` is that load's failure, cleared once a load succeeds, `retry` loads again.

<a id="interface-useQuietResource"></a>

**`useQuietResource`** · `src/frontend/hooks/useResource.ts:65-67` · function · ×14 files · ×18 uses

```ts
export function useQuietResource<T>(resource: Resource<T>, enabled = true): T | undefined
```

The value of `useQuietResourceState`.

<a id="interface-useResource"></a>

**`useResource`** · `src/frontend/hooks/useResource.ts:53-55` · function · ×8 files · ×8 uses

```ts
export function useResource<T>(label: string, resource: Resource<T>, enabled = true): T | undefined
```

`resource`'s value, undefined until loaded, by a startup read. Loads while `enabled` and still unloaded.

<a id="interface-useQuietResourceState"></a>

**`useQuietResourceState`** · `src/frontend/hooks/useResource.ts:58-62` · function · ×3 files · ×3 uses

```ts
export function useQuietResourceState<T>(resource: Resource<T>, enabled = true): { value: T | undefined; error: string | null }
```

`resource`'s value, undefined until loaded, by a quiet read, and why that read failed. Loads while `enabled` and still unloaded.

<a id="interface-useResourceState"></a>

**`useResourceState`** · `src/frontend/hooks/useResource.ts:46-50` · function · ×3 files · ×3 uses

```ts
export function useResourceState<T>(label: string, resource: Resource<T>, enabled = true): { value: T | undefined; error: string | null }
```

`resource`'s value, undefined until loaded, and why its startup read failed. Loads while `enabled` and still unloaded.

<a id="interface-useAnnouncedResource"></a>

**`useAnnouncedResource`** · `src/frontend/hooks/useResource.ts:97-112` · function · ×2 files · ×2 uses

```ts
export function useAnnouncedResource<T>(resource: Resource<T>): { value: T | undefined; error: string | null; readAgain: () => Promise<void> }
```

`resource`'s value for a view that hears of changes itself and then calls `readAgain`, which settles with the read and never
rejects. Loads nothing on its own. `error` says why the last read failed; the value read before stays.

<a id="interface-useQuietResourceFamily"></a>

**`useQuietResourceFamily`** · `src/frontend/hooks/useResource.ts:179-181` · function · ×2 files · ×2 uses

```ts
export function useQuietResourceFamily<T>(family: ResourceFamily<T>, keys: readonly string[], enabled = true): Readonly<Record<string, T>>
```

The values of `useQuietResourceFamilyState`.

<a id="interface-useQuietResourceFamilyState"></a>

**`useQuietResourceFamilyState`** · `src/frontend/hooks/useResource.ts:169-176` · function · ×1 files · ×1 uses

```ts
export function useQuietResourceFamilyState<T>(
  family: ResourceFamily<T>, keys: readonly string[], enabled = true,
): { values: Readonly<Record<string, T>>; errors: Readonly<Record<string, string>> }
```

Like `useResourceFamily`, loading by a quiet read. `errors` says by key why a member without a value could not be read.

<a id="interface-useResourceFamily"></a>

**`useResourceFamily`** · `src/frontend/hooks/useResource.ts:162-166` · function · ×1 files · ×1 uses

```ts
export function useResourceFamily<T>(label: string, family: ResourceFamily<T>, keys: readonly string[]): Readonly<Record<string, T>>
```

Loaded values of `family`'s members under `keys`, the same object while none changed. Loads by a startup read while one is unloaded.
