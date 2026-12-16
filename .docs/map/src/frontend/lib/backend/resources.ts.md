# `src/frontend/lib/backend/resources.ts`

The user-global backend values every tab shows: models, prompts, provider usage, reasoning levels per model, whether…

## Directory

- [`src/frontend/lib/backend/`](../backend.md)

## Imports

- [`src/frontend/lib/backend/api/index.ts`](api/index.ts.md)
- [`src/frontend/lib/backend/deviceId.ts`](deviceId.ts.md)
- [`src/frontend/lib/backend/fileEvents.ts`](fileEvents.ts.md)
- [`src/frontend/lib/backend/syncStream.ts`](syncStream.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/files.ts`](../domain/files.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../domain/projects.ts.md)
- [`src/frontend/lib/domain/types.ts`](../domain/types.ts.md)
- [`src/frontend/lib/paths.ts`](../paths.ts.md)
- [`src/frontend/lib/resource.ts`](../resource.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/chat/ContextUsage.tsx`](../../features/chat/ContextUsage.tsx.md)
- [`src/frontend/features/chat/useChatConfig.ts`](../../features/chat/useChatConfig.ts.md)
- [`src/frontend/features/chat/useFilePicker.ts`](../../features/chat/useFilePicker.ts.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](../../features/editor/architecture/useArchitectureView.ts.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](../../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../../features/pi/RepoWiki.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](../../features/settings/PromptEditor.tsx.md)
- [`src/frontend/features/settings/ReasoningSelector.tsx`](../../features/settings/ReasoningSelector.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`projectDocumentsResource`](#interface-projectDocumentsResource) | constant | ×3 | ×3 | The files each project lists, by project slug, none for a project that no longer exists. | `src/frontend/lib/backend/resources.ts:76-84` |
| [`promptsResource`](#interface-promptsResource) | constant | ×3 | ×3 | Resolved system prompt per prompt slug. | `src/frontend/lib/backend/resources.ts:34` |
| [`architectureResource`](#interface-architectureResource) | constant | ×2 | ×6 | A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives. | `src/frontend/lib/backend/resources.ts:99` |
| [`fileRootsEnabledResource`](#interface-fileRootsEnabledResource) | constant | ×2 | ×3 | Whether any file root is mounted. | `src/frontend/lib/backend/resources.ts:40` |
| [`modelsResource`](#interface-modelsResource) | constant | ×2 | ×3 |  | `src/frontend/lib/backend/resources.ts:28` |
| [`notesResource`](#interface-notesResource) | constant | ×2 | ×2 | Canvases and notes outside any project. | `src/frontend/lib/backend/resources.ts:73` |
| [`refreshProjectDocuments`](#interface-refreshProjectDocuments) | function | ×2 | ×11 | Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it. | `src/frontend/lib/backend/resources.ts:108-110` |
| [`refreshRootTree`](#interface-refreshRootTree) | function | ×2 | ×3 | Read the file mount tree again, after this device mounted, unmounted or changed files on disk. | `src/frontend/lib/backend/resources.ts:127-129` |
| [`rootTreeResource`](#interface-rootTreeResource) | constant | ×2 | ×2 | The file mounts' tree, keyed by the worktree paths shown instead of their clones joined with newlines. | `src/frontend/lib/backend/resources.ts:90` |
| [`allDocumentsResource`](#interface-allDocumentsResource) | constant | ×1 | ×1 | Every document any project references, the document picker's global list. | `src/frontend/lib/backend/resources.ts:87` |
| [`backendConfigResource`](#interface-backendConfigResource) | constant | ×1 | ×1 | The backend's config for this login: default models, host access, Neovim, LearnHarness, the animated background. | `src/frontend/lib/backend/resources.ts:26` |
| [`forgetProjectDocuments`](#interface-forgetProjectDocuments) | function | ×1 | ×2 | Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away. | `src/frontend/lib/backend/resources.ts:121-124` |
| [`historiesResource`](#interface-historiesResource) | constant | ×1 | ×3 | Every chat history file and the branch metadata of each, read together. | `src/frontend/lib/backend/resources.ts:102-105` |
| [`piCatalogResource`](#interface-piCatalogResource) | constant | ×1 | ×1 | Models the Pi gateway serves, with each one's context window and thinking ladder. | `src/frontend/lib/backend/resources.ts:31` |
| [`projectsResource`](#interface-projectsResource) | constant | ×1 | ×2 | The projects, kept current by `watchDocumentLists`. | `src/frontend/lib/backend/resources.ts:70` |
| [`providerUsageResource`](#interface-providerUsageResource) | constant | ×1 | ×2 |  | `src/frontend/lib/backend/resources.ts:57` |
| [`reasoningLevelsResource`](#interface-reasoningLevelsResource) | constant | ×1 | ×1 | Reasoning levels a model accepts, `[]` when it cannot reason. | `src/frontend/lib/backend/resources.ts:37` |
| [`refreshDocumentLists`](#interface-refreshDocumentLists) | function | ×1 | ×1 | Read every document list again, after a change that can reach any project's list. | `src/frontend/lib/backend/resources.ts:116-118` |
| [`refreshProviderUsage`](#interface-refreshProviderUsage) | function | ×1 | ×1 | Read usage past the server's cache into `providerUsageResource`. | `src/frontend/lib/backend/resources.ts:60-62` |
| [`revalidateMounts`](#interface-revalidateMounts) | function | ×1 | ×1 | Read every loaded mount tree and every mount's loaded worktrees again, which change without a change event. | `src/frontend/lib/backend/resources.ts:144-146` |
| [`revalidateOnActivation`](#interface-revalidateOnActivation) | function | ×1 | ×1 | Read again what changes without a change event, once a tab comes to the front. Tabs calling it in one task share one… | `src/frontend/lib/backend/resources.ts:137-141` |
| [`templateSetsResource`](#interface-templateSetsResource) | constant | ×1 | ×1 | The LaTeX template sets a new file can start from. | `src/frontend/lib/backend/resources.ts:96` |
| [`watchDocumentLists`](#interface-watchDocumentLists) | function | ×1 | ×1 | Keep the document lists and the mount tree current for every tab with one subscription. Returns the unsubscribe. | `src/frontend/lib/backend/resources.ts:174-234` |
| [`worktreesResource`](#interface-worktreesResource) | constant | ×1 | ×2 | Worktrees of each mount, by mount path. | `src/frontend/lib/backend/resources.ts:93` |
| [`ProviderUsageState`](#interface-ProviderUsageState) | interface | ×0 | ×0 | Subscription usage of the logins that have limits, null before the first read answered, and whether the latest read… | `src/frontend/lib/backend/resources.ts:43-46` |

<a id="interface-projectDocumentsResource"></a>

**`projectDocumentsResource`** · `src/frontend/lib/backend/resources.ts:76-84` · constant · ×3 files · ×3 uses

```ts
export const projectDocumentsResource
```

The files each project lists, by project slug, none for a project that no longer exists.

<a id="interface-promptsResource"></a>

**`promptsResource`** · `src/frontend/lib/backend/resources.ts:34` · constant · ×3 files · ×3 uses

```ts
export const promptsResource
```

Resolved system prompt per prompt slug.

<a id="interface-architectureResource"></a>

**`architectureResource`** · `src/frontend/lib/backend/resources.ts:99` · constant · ×2 files · ×6 uses

```ts
export const architectureResource
```

A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives.

<a id="interface-fileRootsEnabledResource"></a>

**`fileRootsEnabledResource`** · `src/frontend/lib/backend/resources.ts:40` · constant · ×2 files · ×3 uses

```ts
export const fileRootsEnabledResource
```

Whether any file root is mounted.

<a id="interface-modelsResource"></a>

**`modelsResource`** · `src/frontend/lib/backend/resources.ts:28` · constant · ×2 files · ×3 uses

```ts
export const modelsResource
```

<a id="interface-notesResource"></a>

**`notesResource`** · `src/frontend/lib/backend/resources.ts:73` · constant · ×2 files · ×2 uses

```ts
export const notesResource
```

Canvases and notes outside any project.

<a id="interface-refreshProjectDocuments"></a>

**`refreshProjectDocuments`** · `src/frontend/lib/backend/resources.ts:108-110` · function · ×2 files · ×11 uses

```ts
export async function refreshProjectDocuments(scope: string): Promise<void>
```

Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it.

<a id="interface-refreshRootTree"></a>

**`refreshRootTree`** · `src/frontend/lib/backend/resources.ts:127-129` · function · ×2 files · ×3 uses

```ts
export async function refreshRootTree(): Promise<void>
```

Read the file mount tree again, after this device mounted, unmounted or changed files on disk.

<a id="interface-rootTreeResource"></a>

**`rootTreeResource`** · `src/frontend/lib/backend/resources.ts:90` · constant · ×2 files · ×2 uses

```ts
export const rootTreeResource
```

The file mounts' tree, keyed by the worktree paths shown instead of their clones joined with newlines.

<a id="interface-allDocumentsResource"></a>

**`allDocumentsResource`** · `src/frontend/lib/backend/resources.ts:87` · constant · ×1 files · ×1 uses

```ts
export const allDocumentsResource
```

Every document any project references, the document picker's global list.

<a id="interface-backendConfigResource"></a>

**`backendConfigResource`** · `src/frontend/lib/backend/resources.ts:26` · constant · ×1 files · ×1 uses

```ts
export const backendConfigResource
```

The backend's config for this login: default models, host access, Neovim, LearnHarness, the animated background.

<a id="interface-forgetProjectDocuments"></a>

**`forgetProjectDocuments`** · `src/frontend/lib/backend/resources.ts:121-124` · function · ×1 files · ×2 uses

```ts
export function forgetProjectDocuments(slug: string): void
```

Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away.

<a id="interface-historiesResource"></a>

**`historiesResource`** · `src/frontend/lib/backend/resources.ts:102-105` · constant · ×1 files · ×3 uses

```ts
export const historiesResource
```

Every chat history file and the branch metadata of each, read together.

<a id="interface-piCatalogResource"></a>

**`piCatalogResource`** · `src/frontend/lib/backend/resources.ts:31` · constant · ×1 files · ×1 uses

```ts
export const piCatalogResource
```

Models the Pi gateway serves, with each one's context window and thinking ladder.

<a id="interface-projectsResource"></a>

**`projectsResource`** · `src/frontend/lib/backend/resources.ts:70` · constant · ×1 files · ×2 uses

```ts
export const projectsResource
```

The projects, kept current by `watchDocumentLists`.

<a id="interface-providerUsageResource"></a>

**`providerUsageResource`** · `src/frontend/lib/backend/resources.ts:57` · constant · ×1 files · ×2 uses

```ts
export const providerUsageResource: Resource<ProviderUsageState>
```

<a id="interface-reasoningLevelsResource"></a>

**`reasoningLevelsResource`** · `src/frontend/lib/backend/resources.ts:37` · constant · ×1 files · ×1 uses

```ts
export const reasoningLevelsResource
```

Reasoning levels a model accepts, `[]` when it cannot reason.

<a id="interface-refreshDocumentLists"></a>

**`refreshDocumentLists`** · `src/frontend/lib/backend/resources.ts:116-118` · function · ×1 files · ×1 uses

```ts
export async function refreshDocumentLists(): Promise<void>
```

Read every document list again, after a change that can reach any project's list.

<a id="interface-refreshProviderUsage"></a>

**`refreshProviderUsage`** · `src/frontend/lib/backend/resources.ts:60-62` · function · ×1 files · ×1 uses

```ts
export async function refreshProviderUsage(): Promise<void>
```

Read usage past the server's cache into `providerUsageResource`.

<a id="interface-revalidateMounts"></a>

**`revalidateMounts`** · `src/frontend/lib/backend/resources.ts:144-146` · function · ×1 files · ×1 uses

```ts
export function revalidateMounts(): void
```

Read every loaded mount tree and every mount's loaded worktrees again, which change without a change event.

<a id="interface-revalidateOnActivation"></a>

**`revalidateOnActivation`** · `src/frontend/lib/backend/resources.ts:137-141` · function · ×1 files · ×1 uses

```ts
export function revalidateOnActivation(): void
```

Read again what changes without a change event, once a tab comes to the front. Tabs calling it in one task share one request per value.

- Every project list holding a folder entry, whose disk tree it embeds, or architecture sources, which a file mount keeps on disk
- Every value whose latest re-read failed

<a id="interface-templateSetsResource"></a>

**`templateSetsResource`** · `src/frontend/lib/backend/resources.ts:96` · constant · ×1 files · ×1 uses

```ts
export const templateSetsResource
```

The LaTeX template sets a new file can start from.

<a id="interface-watchDocumentLists"></a>

**`watchDocumentLists`** · `src/frontend/lib/backend/resources.ts:174-234` · function · ×1 files · ×1 uses

```ts
export function watchDocumentLists(): () => void
```

Keep the document lists and the mount tree current for every tab with one subscription. Returns the unsubscribe.

- A mount added or removed, on any device or by listing Pi sessions (which mounts their repositories), reads the mounts again
- A change to the project catalog, on any device, reads the projects again
- A change to a project's file list, on any device, reads that project's documents and all documents again
- A deleted project lists nothing, all documents read again
- A note created or moved on any device reads the notes again
- An architecture source created or moved on any device reads its project's list again, a deleted one leaves it
- A change to a project's architecture on another device reads its workspace again (this device's writes set their answer), or forgets it while no window shows it
- A file deleted here or elsewhere leaves every list at once, a list reads again when the file lay in one of its folder entries
- A file created inside a folder entry or a mount, or a mounted file renamed, reads the lists that show it again
- New chat histories read the projects again, whose entries show the chats' labels; not the first histories read, which the projects' own startup read already reflects

<a id="interface-worktreesResource"></a>

**`worktreesResource`** · `src/frontend/lib/backend/resources.ts:93` · constant · ×1 files · ×2 uses

```ts
export const worktreesResource
```

Worktrees of each mount, by mount path.

<a id="interface-ProviderUsageState"></a>

**`ProviderUsageState`** · `src/frontend/lib/backend/resources.ts:43-46` · interface · ×0 files · ×0 uses

```ts
export interface ProviderUsageState
```

Subscription usage of the logins that have limits, null before the first read answered, and whether the latest read failed.
