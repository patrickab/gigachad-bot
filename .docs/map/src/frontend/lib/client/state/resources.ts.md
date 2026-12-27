# `src/frontend/lib/client/state/resources.ts`

Holds the app-wide backend values (models, agents, projects, documents, mounts, chats) and keeps them current.

Every tab reads the same module-level values, so a change made in one tab shows in all. One subscription to change and file events decides which lists have to be read again.

Consumes:
- The backend calls of the API modules
- The change feed, this device's own changes included, and the file events
- The key conventions of chats, projects, notes and architecture sources

Provides:
- One shared resource per value, or a family of them by project, mount or model
- Re-reads after a change, when a tab comes to the front, when a checkout changes and for mounts
- The rule by which an answer equal as JSON keeps the held value, also used by the factory reads

Invariants:
- The lists follow changes only while `watchDocumentLists` is subscribed
- Reads call the client at load time, never at import, so tests that mock part of the client can still import this module

Facts:
- The list of agents has no change event and the owner's files are edited outside the app: a picker has to read it on every mount
- A mount added or removed (`vault_root` change) also reads the projects again, whose `folder` the backend resolves over the mounts
- A write of a chat the histories already hold does not read them again, since every answer autosaves its chat; `files` holds only chats outside projects, `branchMeta` also project chats
- Chats the histories leave out (hidden folders, `_` files inside projects) read them again on every write
- Agents, projects, plugins, project document lists, architectures, mount trees and worktrees keep their identity when a re-read answers the same JSON; loose notes and the list of all documents re-render their readers on every read
- The mount tree is read shallow: its key is the JSON of the shown worktrees, the expanded folders (sorted) and the whole-listed ones, and a folder without `children` is not listed yet
- A mount's worktrees are keyed by mount and selected checkout joined with a newline
- A changed checkout re-reads every loaded mount tree and the worktrees of that mount only, since each worktree list costs a git status
- Worktrees, mount trees, plugins, folder entries and architecture sources on disk can change without a change event: they are read again on activation or on demand
- This device's own architecture changes do not read the workspace again: the architecture editors set the write's answer directly
- A failed usage read keeps the last reports and sets a flag instead of rejecting
- A project that answers 404 has an empty document list
- New chat histories also read the projects again, whose entries show chat labels, except on the first histories read

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/http/deviceId.ts`](../http/deviceId.ts.md)
- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/client/state/fileEvents.ts`](fileEvents.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
- [`src/frontend/lib/client/streams/changes.ts`](../streams/changes.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../domain/files.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../domain/projects.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)
- [`src/frontend/lib/paths.ts`](../../paths.ts.md)

## Imported by

- [`src/frontend/lib/client/api/references.ts`](../api/references.ts.md)
- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/documentChanges.ts`](documentChanges.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](factoryReads.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](sessionRows.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`projectDocumentsResource`](#interface-projectDocumentsResource) | constant | ×7 | ×7 | The files each project lists, by project slug, none for a project that no longer exists. | `src/frontend/lib/client/state/resources.ts:134-142` |
| [`projectsResource`](#interface-projectsResource) | constant | ×6 | ×9 | The projects, kept current by `watchDocumentLists`. | `src/frontend/lib/client/state/resources.ts:128` |
| [`modelsResource`](#interface-modelsResource) | constant | ×4 | ×5 |  | `src/frontend/lib/client/state/resources.ts:76` |
| [`notesResource`](#interface-notesResource) | constant | ×4 | ×5 | Canvases and notes outside any project. | `src/frontend/lib/client/state/resources.ts:131` |
| [`rootTreeKey`](#interface-rootTreeKey) | constant | ×4 | ×6 | The key of `rootTreeResource`; the same folders in another order are the same key. | `src/frontend/lib/client/state/resources.ts:148-149` |
| [`rootTreeResource`](#interface-rootTreeResource) | constant | ×4 | ×6 | The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is… | `src/frontend/lib/client/state/resources.ts:152` |
| [`agentsResource`](#interface-agentsResource) | constant | ×3 | ×3 | The agents a new thread can start with; a picker reads it on every mount, as the owner's files are edited outside the… | `src/frontend/lib/client/state/resources.ts:82` |
| [`architectureResource`](#interface-architectureResource) | constant | ×3 | ×8 | A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives. | `src/frontend/lib/client/state/resources.ts:167-170` |
| [`claudeApiKeysResource`](#interface-claudeApiKeysResource) | constant | ×3 | ×4 | The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only. | `src/frontend/lib/client/state/resources.ts:117` |
| [`promptsResource`](#interface-promptsResource) | constant | ×3 | ×3 | Resolved system prompt per prompt slug. | `src/frontend/lib/client/state/resources.ts:85` |
| [`watchDocumentLists`](#interface-watchDocumentLists) | function | ×3 | ×3 | Keep the document lists and the mount tree current for every tab with one subscription. Returns the unsubscribe. | `src/frontend/lib/client/state/resources.ts:267-331` |
| [`KEEP_EQUAL`](#interface-KEEP_EQUAL) | constant | ×2 | ×3 | For values read again without a known change: an answer equal as JSON keeps the held value, so nothing renders. | `src/frontend/lib/client/state/resources.ts:28` |
| [`allDocumentsResource`](#interface-allDocumentsResource) | constant | ×2 | ×2 | Every document any project references, the document picker's global list. | `src/frontend/lib/client/state/resources.ts:145` |
| [`backendConfigResource`](#interface-backendConfigResource) | constant | ×2 | ×3 | The backend's config for this login: default models, host access, Neovim, the animated background. | `src/frontend/lib/client/state/resources.ts:31` |
| [`fileRootsEnabledResource`](#interface-fileRootsEnabledResource) | constant | ×2 | ×3 | Whether any file root is mounted. | `src/frontend/lib/client/state/resources.ts:94` |
| [`hostsResource`](#interface-hostsResource) | constant | ×2 | ×2 | The hosts of the network; each read asks them again whether they answer. | `src/frontend/lib/client/state/resources.ts:125` |
| [`piCatalogResource`](#interface-piCatalogResource) | constant | ×2 | ×2 | Models the Pi gateway serves, with each one's context window and thinking ladder. | `src/frontend/lib/client/state/resources.ts:79` |
| [`refreshProjectDocuments`](#interface-refreshProjectDocuments) | function | ×2 | ×11 | Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it. | `src/frontend/lib/client/state/resources.ts:179-181` |
| [`refreshProviderUsage`](#interface-refreshProviderUsage) | function | ×2 | ×3 | Read usage past the server's cache into `providerUsageResource`. | `src/frontend/lib/client/state/resources.ts:120-122` |
| [`refreshRootTree`](#interface-refreshRootTree) | function | ×2 | ×3 | Read the file mount tree again, after this device mounted, unmounted or changed files on disk. | `src/frontend/lib/client/state/resources.ts:198-200` |
| [`revalidateMounts`](#interface-revalidateMounts) | function | ×2 | ×2 | Read every loaded mount tree and every mount's loaded worktrees again, which change without a change event. | `src/frontend/lib/client/state/resources.ts:224-226` |
| [`chatToolsResource`](#interface-chatToolsResource) | constant | ×1 | ×1 | The names of the tools a chat may enable. | `src/frontend/lib/client/state/resources.ts:74` |
| [`claudeAccountsResource`](#interface-claudeAccountsResource) | constant | ×1 | ×3 | The Claude subscriptions Pi can use; a switch on another host shows with the next read. | `src/frontend/lib/client/state/resources.ts:114` |
| [`forgetProjectDocuments`](#interface-forgetProjectDocuments) | function | ×1 | ×2 | Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away. | `src/frontend/lib/client/state/resources.ts:192-195` |
| [`historiesResource`](#interface-historiesResource) | constant | ×1 | ×3 | Every chat history file and the branch metadata of each, read together. | `src/frontend/lib/client/state/resources.ts:173-176` |
| [`loadBackendConfigAtStart`](#interface-loadBackendConfigAtStart) | function | ×1 | ×1 | Load the config for a page without a `SettingsProvider` (the phone's), again until it is read. Each attempt is bounded:… | `src/frontend/lib/client/state/resources.ts:43-71` |
| [`pluginsResource`](#interface-pluginsResource) | constant | ×1 | ×2 | The plugins of every project that has one, by project slug; their folders change without an event. | `src/frontend/lib/client/state/resources.ts:91` |
| [`previewModelsResource`](#interface-previewModelsResource) | constant | ×1 | ×2 | What a preview's model calls run on, null outside a preview. | `src/frontend/lib/client/state/resources.ts:34` |
| [`providerUsageResource`](#interface-providerUsageResource) | constant | ×1 | ×2 |  | `src/frontend/lib/client/state/resources.ts:111` |
| [`reasoningLevelsResource`](#interface-reasoningLevelsResource) | constant | ×1 | ×1 | Reasoning levels a model accepts, `[]` when it cannot reason. | `src/frontend/lib/client/state/resources.ts:88` |
| [`refreshDocumentLists`](#interface-refreshDocumentLists) | function | ×1 | ×1 | Read every document list again, after a change that can reach any project's list. | `src/frontend/lib/client/state/resources.ts:187-189` |
| [`revalidateCheckout`](#interface-revalidateCheckout) | function | ×1 | ×1 | Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs… | `src/frontend/lib/client/state/resources.ts:218-221` |
| [`revalidateOnActivation`](#interface-revalidateOnActivation) | function | ×1 | ×1 | Read again what changes without a change event, once a tab comes to the front. Tabs calling it in one task share one… | `src/frontend/lib/client/state/resources.ts:210-215` |
| [`templateSetsResource`](#interface-templateSetsResource) | constant | ×1 | ×1 | The LaTeX template sets a new file can start from. | `src/frontend/lib/client/state/resources.ts:164` |
| [`worktreesKey`](#interface-worktreesKey) | constant | ×1 | ×2 | The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too. | `src/frontend/lib/client/state/resources.ts:155` |
| [`worktreesResource`](#interface-worktreesResource) | constant | ×1 | ×2 | Worktrees of each mount, by `worktreesKey`. | `src/frontend/lib/client/state/resources.ts:158-161` |
| [`ProviderUsageState`](#interface-ProviderUsageState) | interface | ×0 | ×0 | Subscription usage of the logins that have limits, null before the first read answered, and whether the latest read… | `src/frontend/lib/client/state/resources.ts:97-100` |

<a id="interface-projectDocumentsResource"></a>

**`projectDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:134-142` · constant · ×7 files · ×7 uses

```ts
export const projectDocumentsResource
```

The files each project lists, by project slug, none for a project that no longer exists.

<a id="interface-projectsResource"></a>

**`projectsResource`** · `src/frontend/lib/client/state/resources.ts:128` · constant · ×6 files · ×9 uses

```ts
export const projectsResource
```

The projects, kept current by `watchDocumentLists`.

<a id="interface-modelsResource"></a>

**`modelsResource`** · `src/frontend/lib/client/state/resources.ts:76` · constant · ×4 files · ×5 uses

```ts
export const modelsResource
```

<a id="interface-notesResource"></a>

**`notesResource`** · `src/frontend/lib/client/state/resources.ts:131` · constant · ×4 files · ×5 uses

```ts
export const notesResource
```

Canvases and notes outside any project.

<a id="interface-rootTreeKey"></a>

**`rootTreeKey`** · `src/frontend/lib/client/state/resources.ts:148-149` · constant · ×4 files · ×6 uses

```ts
export const rootTreeKey
```

The key of `rootTreeResource`; the same folders in another order are the same key.

<a id="interface-rootTreeResource"></a>

**`rootTreeResource`** · `src/frontend/lib/client/state/resources.ts:152` · constant · ×4 files · ×6 uses

```ts
export const rootTreeResource
```

The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is shown.

<a id="interface-agentsResource"></a>

**`agentsResource`** · `src/frontend/lib/client/state/resources.ts:82` · constant · ×3 files · ×3 uses

```ts
export const agentsResource
```

The agents a new thread can start with; a picker reads it on every mount, as the owner's files are edited outside the app.

<a id="interface-architectureResource"></a>

**`architectureResource`** · `src/frontend/lib/client/state/resources.ts:167-170` · constant · ×3 files · ×8 uses

```ts
export const architectureResource
```

A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives.

<a id="interface-claudeApiKeysResource"></a>

**`claudeApiKeysResource`** · `src/frontend/lib/client/state/resources.ts:117` · constant · ×3 files · ×4 uses

```ts
export const claudeApiKeysResource: Resource<ApiCredit[]>
```

The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only.

<a id="interface-promptsResource"></a>

**`promptsResource`** · `src/frontend/lib/client/state/resources.ts:85` · constant · ×3 files · ×3 uses

```ts
export const promptsResource
```

Resolved system prompt per prompt slug.

<a id="interface-watchDocumentLists"></a>

**`watchDocumentLists`** · `src/frontend/lib/client/state/resources.ts:267-331` · function · ×3 files · ×3 uses

```ts
export function watchDocumentLists(): () => void
```

Keep the document lists and the mount tree current for every tab with one subscription. Returns the unsubscribe.

- A chat created, moved or deleted on any device reads the chat histories again, not the save of a listed one
- A mount added or removed, on any device or by listing Pi sessions (which mounts their repositories), reads the mounts again, and the projects, whose folder can be a mount
- A change to the project catalog, on any device, reads the projects again
- A change to a project's file list, on any device, reads that project's documents and all documents again
- A deleted project lists nothing, all documents read again
- A note created or moved on any device reads the notes again
- An architecture source created or moved on any device reads its project's list again, a deleted one leaves it
- A change to a project's architecture on another device reads its workspace again (this device's writes set their answer), or forgets it while no window shows it
- A file deleted here or elsewhere leaves every list at once, a list reads again when the file lay in one of its folder entries
- A file created inside a folder entry or a mount, or a mounted file renamed, reads the lists that show it again
- New chat histories read the projects again, whose entries show the chats' labels; not the first histories read, which the projects' own startup read already reflects

<a id="interface-KEEP_EQUAL"></a>

**`KEEP_EQUAL`** · `src/frontend/lib/client/state/resources.ts:28` · constant · ×2 files · ×3 uses

```ts
export const KEEP_EQUAL
```

For values read again without a known change: an answer equal as JSON keeps the held value, so nothing renders.

<a id="interface-allDocumentsResource"></a>

**`allDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:145` · constant · ×2 files · ×2 uses

```ts
export const allDocumentsResource
```

Every document any project references, the document picker's global list.

<a id="interface-backendConfigResource"></a>

**`backendConfigResource`** · `src/frontend/lib/client/state/resources.ts:31` · constant · ×2 files · ×3 uses

```ts
export const backendConfigResource
```

The backend's config for this login: default models, host access, Neovim, the animated background.

<a id="interface-fileRootsEnabledResource"></a>

**`fileRootsEnabledResource`** · `src/frontend/lib/client/state/resources.ts:94` · constant · ×2 files · ×3 uses

```ts
export const fileRootsEnabledResource
```

Whether any file root is mounted.

<a id="interface-hostsResource"></a>

**`hostsResource`** · `src/frontend/lib/client/state/resources.ts:125` · constant · ×2 files · ×2 uses

```ts
export const hostsResource
```

The hosts of the network; each read asks them again whether they answer.

<a id="interface-piCatalogResource"></a>

**`piCatalogResource`** · `src/frontend/lib/client/state/resources.ts:79` · constant · ×2 files · ×2 uses

```ts
export const piCatalogResource
```

Models the Pi gateway serves, with each one's context window and thinking ladder.

<a id="interface-refreshProjectDocuments"></a>

**`refreshProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:179-181` · function · ×2 files · ×11 uses

```ts
export async function refreshProjectDocuments(scope: string): Promise<void>
```

Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it.

<a id="interface-refreshProviderUsage"></a>

**`refreshProviderUsage`** · `src/frontend/lib/client/state/resources.ts:120-122` · function · ×2 files · ×3 uses

```ts
export async function refreshProviderUsage(): Promise<void>
```

Read usage past the server's cache into `providerUsageResource`.

<a id="interface-refreshRootTree"></a>

**`refreshRootTree`** · `src/frontend/lib/client/state/resources.ts:198-200` · function · ×2 files · ×3 uses

```ts
export async function refreshRootTree(): Promise<void>
```

Read the file mount tree again, after this device mounted, unmounted or changed files on disk.

<a id="interface-revalidateMounts"></a>

**`revalidateMounts`** · `src/frontend/lib/client/state/resources.ts:224-226` · function · ×2 files · ×2 uses

```ts
export function revalidateMounts(): void
```

Read every loaded mount tree and every mount's loaded worktrees again, which change without a change event.

<a id="interface-chatToolsResource"></a>

**`chatToolsResource`** · `src/frontend/lib/client/state/resources.ts:74` · constant · ×1 files · ×1 uses

```ts
export const chatToolsResource
```

The names of the tools a chat may enable.

<a id="interface-claudeAccountsResource"></a>

**`claudeAccountsResource`** · `src/frontend/lib/client/state/resources.ts:114` · constant · ×1 files · ×3 uses

```ts
export const claudeAccountsResource: Resource<ClaudeAccounts>
```

The Claude subscriptions Pi can use; a switch on another host shows with the next read.

<a id="interface-forgetProjectDocuments"></a>

**`forgetProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:192-195` · function · ×1 files · ×2 uses

```ts
export function forgetProjectDocuments(slug: string): void
```

Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away.

<a id="interface-historiesResource"></a>

**`historiesResource`** · `src/frontend/lib/client/state/resources.ts:173-176` · constant · ×1 files · ×3 uses

```ts
export const historiesResource
```

Every chat history file and the branch metadata of each, read together.

<a id="interface-loadBackendConfigAtStart"></a>

**`loadBackendConfigAtStart`** · `src/frontend/lib/client/state/resources.ts:43-71` · function · ×1 files · ×1 uses

```ts
export function loadBackendConfigAtStart(): () => void
```

Load the config for a page without a `SettingsProvider` (the phone's), again until it is read. Each attempt is bounded:
one that hangs on a dead connection is aborted and the next takes a fresh one. A refused login
(401, 403) is not repeated. Returns the stop.

<a id="interface-pluginsResource"></a>

**`pluginsResource`** · `src/frontend/lib/client/state/resources.ts:91` · constant · ×1 files · ×2 uses

```ts
export const pluginsResource
```

The plugins of every project that has one, by project slug; their folders change without an event.

<a id="interface-previewModelsResource"></a>

**`previewModelsResource`** · `src/frontend/lib/client/state/resources.ts:34` · constant · ×1 files · ×2 uses

```ts
export const previewModelsResource
```

What a preview's model calls run on, null outside a preview.

<a id="interface-providerUsageResource"></a>

**`providerUsageResource`** · `src/frontend/lib/client/state/resources.ts:111` · constant · ×1 files · ×2 uses

```ts
export const providerUsageResource: Resource<ProviderUsageState>
```

<a id="interface-reasoningLevelsResource"></a>

**`reasoningLevelsResource`** · `src/frontend/lib/client/state/resources.ts:88` · constant · ×1 files · ×1 uses

```ts
export const reasoningLevelsResource
```

Reasoning levels a model accepts, `[]` when it cannot reason.

<a id="interface-refreshDocumentLists"></a>

**`refreshDocumentLists`** · `src/frontend/lib/client/state/resources.ts:187-189` · function · ×1 files · ×1 uses

```ts
export async function refreshDocumentLists(): Promise<void>
```

Read every document list again, after a change that can reach any project's list.

<a id="interface-revalidateCheckout"></a>

**`revalidateCheckout`** · `src/frontend/lib/client/state/resources.ts:218-221` · function · ×1 files · ×1 uses

```ts
export function revalidateCheckout(mount: string, checkout: string): void
```

Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs a git status.

<a id="interface-revalidateOnActivation"></a>

**`revalidateOnActivation`** · `src/frontend/lib/client/state/resources.ts:210-215` · function · ×1 files · ×1 uses

```ts
export function revalidateOnActivation(): void
```

Read again what changes without a change event, once a tab comes to the front. Tabs calling it in one task share one request per value.

- Every project list holding a folder entry, whose disk tree it embeds, or architecture sources, which a file mount keeps on disk
- Every project's architecture, whose `.c4` files an agent or a git checkout can change on disk; one no longer shown is forgotten
- The plugins of every project
- Every value whose latest re-read failed

<a id="interface-templateSetsResource"></a>

**`templateSetsResource`** · `src/frontend/lib/client/state/resources.ts:164` · constant · ×1 files · ×1 uses

```ts
export const templateSetsResource
```

The LaTeX template sets a new file can start from.

<a id="interface-worktreesKey"></a>

**`worktreesKey`** · `src/frontend/lib/client/state/resources.ts:155` · constant · ×1 files · ×2 uses

```ts
export const worktreesKey
```

The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too.

<a id="interface-worktreesResource"></a>

**`worktreesResource`** · `src/frontend/lib/client/state/resources.ts:158-161` · constant · ×1 files · ×2 uses

```ts
export const worktreesResource
```

Worktrees of each mount, by `worktreesKey`.

<a id="interface-ProviderUsageState"></a>

**`ProviderUsageState`** · `src/frontend/lib/client/state/resources.ts:97-100` · interface · ×0 files · ×0 uses

```ts
export interface ProviderUsageState
```

Subscription usage of the logins that have limits, null before the first read answered, and whether the latest read failed.
