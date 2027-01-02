# `src/frontend/lib/client/state/resources.ts`

Holds the app-wide backend values (models, agents, projects, documents, mounts, chats) and keeps them current.

Every tab reads the same module-level values, so a change made in one tab shows in all. One subscription to change and file events decides which lists have to be read again.

Consumes:
- The backend calls of the API modules
- The change feed, this page's own changes included, and the file events
- The key conventions of chats, projects, notes, models, prompts and architecture sources

Provides:
- One shared resource per value, or a family of them by project, mount or model
- Re-reads after a change, when a tab comes to the front, when a checkout changes and for mounts
- The rule by which an answer equal as JSON keeps the held value, also used by the factory reads

Invariants:
- The lists, models and prompts follow change events only while `watchDocumentLists` is subscribed
- Reads call the client at load time, never at import, so tests that mock part of the client can still import this module

Facts:
- The list of agents has no change event and the owner's files are edited outside the app: a picker has to read it on every mount
- A change of a `model/` key reads the models and the backend config, which carries the default models, again; one of a `prompt/` key reads the prompts again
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
- [`src/frontend/lib/client/state/threadChanges.ts`](threadChanges.ts.md)
- [`src/frontend/lib/client/state/threadWorkspace.ts`](threadWorkspace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`projectDocumentsResource`](#interface-projectDocumentsResource) | constant | ×7 | ×7 | The files each project lists, by project slug, none for a project that no longer exists. | `src/frontend/lib/client/state/resources.ts:105-113` |
| [`projectsResource`](#interface-projectsResource) | constant | ×7 | ×10 |  | `src/frontend/lib/client/state/resources.ts:99` |
| [`modelsResource`](#interface-modelsResource) | constant | ×4 | ×5 |  | `src/frontend/lib/client/state/resources.ts:48` |
| [`notesResource`](#interface-notesResource) | constant | ×4 | ×5 | Canvases and notes outside any project. | `src/frontend/lib/client/state/resources.ts:102` |
| [`rootTreeKey`](#interface-rootTreeKey) | constant | ×4 | ×6 | The key of `rootTreeResource`; the same folders in another order are the same key. | `src/frontend/lib/client/state/resources.ts:119-120` |
| [`rootTreeResource`](#interface-rootTreeResource) | constant | ×4 | ×6 | The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is… | `src/frontend/lib/client/state/resources.ts:123` |
| [`KEEP_EQUAL`](#interface-KEEP_EQUAL) | constant | ×3 | ×7 | For values read again without a known change: an answer equal as JSON keeps the held value, so nothing renders. | `src/frontend/lib/client/state/resources.ts:23` |
| [`agentsResource`](#interface-agentsResource) | constant | ×3 | ×3 | The agents a new thread can start with, whose files the owner edits outside the app. | `src/frontend/lib/client/state/resources.ts:54` |
| [`architectureResource`](#interface-architectureResource) | constant | ×3 | ×8 | A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives. | `src/frontend/lib/client/state/resources.ts:138-141` |
| [`backendConfigResource`](#interface-backendConfigResource) | constant | ×3 | ×5 | The backend's config for this login: default models, host access, Neovim, the animated background. | `src/frontend/lib/client/state/resources.ts:26` |
| [`claudeApiKeysResource`](#interface-claudeApiKeysResource) | constant | ×3 | ×5 | The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only. | `src/frontend/lib/client/state/resources.ts:89` |
| [`promptsResource`](#interface-promptsResource) | constant | ×3 | ×3 | Resolved system prompt per prompt slug. | `src/frontend/lib/client/state/resources.ts:57` |
| [`watchDocumentLists`](#interface-watchDocumentLists) | function | ×3 | ×3 | Keep the projects, the document lists, the file mounts, the chat histories, the models and the prompts current with… | `src/frontend/lib/client/state/resources.ts:229-301` |
| [`allDocumentsResource`](#interface-allDocumentsResource) | constant | ×2 | ×2 | Every document any project references, the document picker's global list. | `src/frontend/lib/client/state/resources.ts:116` |
| [`chatToolsResource`](#interface-chatToolsResource) | constant | ×2 | ×3 | The names of the tools a chat may enable. | `src/frontend/lib/client/state/resources.ts:46` |
| [`claudeAccountsResource`](#interface-claudeAccountsResource) | constant | ×2 | ×4 | The Claude subscriptions Pi can use; a switch on another host shows with the next read. | `src/frontend/lib/client/state/resources.ts:86` |
| [`fileRootsEnabledResource`](#interface-fileRootsEnabledResource) | constant | ×2 | ×3 | Whether any file root is mounted. | `src/frontend/lib/client/state/resources.ts:66` |
| [`hostsResource`](#interface-hostsResource) | constant | ×2 | ×2 | The hosts of the network; each read asks them again whether they answer. | `src/frontend/lib/client/state/resources.ts:97` |
| [`onChatChange`](#interface-onChatChange) | function | ×2 | ×2 | Call `listener` with the history file of every chat another device wrote, moved away or deleted. Returns the… | `src/frontend/lib/client/state/resources.ts:209-214` |
| [`piCatalogResource`](#interface-piCatalogResource) | constant | ×2 | ×2 | Models the Pi gateway serves, with each one's context window and thinking ladder. | `src/frontend/lib/client/state/resources.ts:51` |
| [`refreshProjectDocuments`](#interface-refreshProjectDocuments) | function | ×2 | ×11 | Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it. | `src/frontend/lib/client/state/resources.ts:150-152` |
| [`refreshProviderUsage`](#interface-refreshProviderUsage) | function | ×2 | ×3 | Read usage past the server's cache into `providerUsageResource`. | `src/frontend/lib/client/state/resources.ts:92-94` |
| [`refreshRootTree`](#interface-refreshRootTree) | function | ×2 | ×3 | Read the file mount tree again, after this device mounted, unmounted or changed files on disk. | `src/frontend/lib/client/state/resources.ts:169-171` |
| [`revalidateMounts`](#interface-revalidateMounts) | function | ×2 | ×4 | Read every loaded mount tree and every mount's loaded worktrees again. | `src/frontend/lib/client/state/resources.ts:192-194` |
| [`forgetProjectDocuments`](#interface-forgetProjectDocuments) | function | ×1 | ×2 | Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away. | `src/frontend/lib/client/state/resources.ts:163-166` |
| [`historiesResource`](#interface-historiesResource) | constant | ×1 | ×2 | Every chat history file and the branch metadata of each, read together. | `src/frontend/lib/client/state/resources.ts:144-147` |
| [`loadBackendConfigAtStart`](#interface-loadBackendConfigAtStart) | function | ×1 | ×1 | Load the config for a page without a `SettingsProvider`, again until it is read; a refused login (401, 403) is not… | `src/frontend/lib/client/state/resources.ts:37-43` |
| [`pluginsResource`](#interface-pluginsResource) | constant | ×1 | ×2 | The plugins of every project that has one, by project slug; their folders change without an event. | `src/frontend/lib/client/state/resources.ts:63` |
| [`previewModelsResource`](#interface-previewModelsResource) | constant | ×1 | ×2 | What a preview's model calls run on, null outside a preview. | `src/frontend/lib/client/state/resources.ts:29` |
| [`providerUsageResource`](#interface-providerUsageResource) | constant | ×1 | ×2 |  | `src/frontend/lib/client/state/resources.ts:83` |
| [`reasoningLevelsResource`](#interface-reasoningLevelsResource) | constant | ×1 | ×1 | Reasoning levels a model accepts, `[]` when it cannot reason. | `src/frontend/lib/client/state/resources.ts:60` |
| [`refreshDocumentLists`](#interface-refreshDocumentLists) | function | ×1 | ×1 | Read every document list again, after a change that can reach any project's list. | `src/frontend/lib/client/state/resources.ts:158-160` |
| [`revalidateCheckout`](#interface-revalidateCheckout) | function | ×1 | ×1 | Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs… | `src/frontend/lib/client/state/resources.ts:186-189` |
| [`revalidateOnActivation`](#interface-revalidateOnActivation) | function | ×1 | ×1 | Read again what can change without a change event, for a tab that comes to the front: project lists and architectures… | `src/frontend/lib/client/state/resources.ts:177-183` |
| [`templateSetsResource`](#interface-templateSetsResource) | constant | ×1 | ×1 | The LaTeX template sets a new file can start from. | `src/frontend/lib/client/state/resources.ts:135` |
| [`worktreesKey`](#interface-worktreesKey) | constant | ×1 | ×2 | The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too. | `src/frontend/lib/client/state/resources.ts:126` |
| [`worktreesResource`](#interface-worktreesResource) | constant | ×1 | ×2 | Worktrees of each mount, by `worktreesKey`. | `src/frontend/lib/client/state/resources.ts:129-132` |
| [`ProviderUsageState`](#interface-ProviderUsageState) | interface | ×0 | ×0 | Subscription usage of the logins that have limits, null before the first read answered, and whether the latest read… | `src/frontend/lib/client/state/resources.ts:69-72` |

<a id="interface-projectDocumentsResource"></a>

**`projectDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:105-113` · constant · ×7 files · ×7 uses

```ts
export const projectDocumentsResource
```

The files each project lists, by project slug, none for a project that no longer exists.

<a id="interface-projectsResource"></a>

**`projectsResource`** · `src/frontend/lib/client/state/resources.ts:99` · constant · ×7 files · ×10 uses

```ts
export const projectsResource
```

<a id="interface-modelsResource"></a>

**`modelsResource`** · `src/frontend/lib/client/state/resources.ts:48` · constant · ×4 files · ×5 uses

```ts
export const modelsResource
```

<a id="interface-notesResource"></a>

**`notesResource`** · `src/frontend/lib/client/state/resources.ts:102` · constant · ×4 files · ×5 uses

```ts
export const notesResource
```

Canvases and notes outside any project.

<a id="interface-rootTreeKey"></a>

**`rootTreeKey`** · `src/frontend/lib/client/state/resources.ts:119-120` · constant · ×4 files · ×6 uses

```ts
export const rootTreeKey
```

The key of `rootTreeResource`; the same folders in another order are the same key.

<a id="interface-rootTreeResource"></a>

**`rootTreeResource`** · `src/frontend/lib/client/state/resources.ts:123` · constant · ×4 files · ×6 uses

```ts
export const rootTreeResource
```

The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is shown.

<a id="interface-KEEP_EQUAL"></a>

**`KEEP_EQUAL`** · `src/frontend/lib/client/state/resources.ts:23` · constant · ×3 files · ×7 uses

```ts
export const KEEP_EQUAL
```

For values read again without a known change: an answer equal as JSON keeps the held value, so nothing renders.

<a id="interface-agentsResource"></a>

**`agentsResource`** · `src/frontend/lib/client/state/resources.ts:54` · constant · ×3 files · ×3 uses

```ts
export const agentsResource
```

The agents a new thread can start with, whose files the owner edits outside the app.

<a id="interface-architectureResource"></a>

**`architectureResource`** · `src/frontend/lib/client/state/resources.ts:138-141` · constant · ×3 files · ×8 uses

```ts
export const architectureResource
```

A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives.

<a id="interface-backendConfigResource"></a>

**`backendConfigResource`** · `src/frontend/lib/client/state/resources.ts:26` · constant · ×3 files · ×5 uses

```ts
export const backendConfigResource
```

The backend's config for this login: default models, host access, Neovim, the animated background.

<a id="interface-claudeApiKeysResource"></a>

**`claudeApiKeysResource`** · `src/frontend/lib/client/state/resources.ts:89` · constant · ×3 files · ×5 uses

```ts
export const claudeApiKeysResource: Resource<ApiCredit[]>
```

The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only.

<a id="interface-promptsResource"></a>

**`promptsResource`** · `src/frontend/lib/client/state/resources.ts:57` · constant · ×3 files · ×3 uses

```ts
export const promptsResource
```

Resolved system prompt per prompt slug.

<a id="interface-watchDocumentLists"></a>

**`watchDocumentLists`** · `src/frontend/lib/client/state/resources.ts:229-301` · function · ×3 files · ×3 uses

```ts
export function watchDocumentLists(): () => void
```

Keep the projects, the document lists, the file mounts, the chat histories, the models and the prompts current with changes made on any device, this one included. Returns the stop.

<a id="interface-allDocumentsResource"></a>

**`allDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:116` · constant · ×2 files · ×2 uses

```ts
export const allDocumentsResource
```

Every document any project references, the document picker's global list.

<a id="interface-chatToolsResource"></a>

**`chatToolsResource`** · `src/frontend/lib/client/state/resources.ts:46` · constant · ×2 files · ×3 uses

```ts
export const chatToolsResource
```

The names of the tools a chat may enable.

<a id="interface-claudeAccountsResource"></a>

**`claudeAccountsResource`** · `src/frontend/lib/client/state/resources.ts:86` · constant · ×2 files · ×4 uses

```ts
export const claudeAccountsResource: Resource<ClaudeAccounts>
```

The Claude subscriptions Pi can use; a switch on another host shows with the next read.

<a id="interface-fileRootsEnabledResource"></a>

**`fileRootsEnabledResource`** · `src/frontend/lib/client/state/resources.ts:66` · constant · ×2 files · ×3 uses

```ts
export const fileRootsEnabledResource
```

Whether any file root is mounted.

<a id="interface-hostsResource"></a>

**`hostsResource`** · `src/frontend/lib/client/state/resources.ts:97` · constant · ×2 files · ×2 uses

```ts
export const hostsResource
```

The hosts of the network; each read asks them again whether they answer.

<a id="interface-onChatChange"></a>

**`onChatChange`** · `src/frontend/lib/client/state/resources.ts:209-214` · function · ×2 files · ×2 uses

```ts
export function onChatChange(listener: (historyFile: string) => void): () => void
```

Call `listener` with the history file of every chat another device wrote, moved away or deleted. Returns the unsubscribe.

<a id="interface-piCatalogResource"></a>

**`piCatalogResource`** · `src/frontend/lib/client/state/resources.ts:51` · constant · ×2 files · ×2 uses

```ts
export const piCatalogResource
```

Models the Pi gateway serves, with each one's context window and thinking ladder.

<a id="interface-refreshProjectDocuments"></a>

**`refreshProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:150-152` · function · ×2 files · ×11 uses

```ts
export async function refreshProjectDocuments(scope: string): Promise<void>
```

Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it.

<a id="interface-refreshProviderUsage"></a>

**`refreshProviderUsage`** · `src/frontend/lib/client/state/resources.ts:92-94` · function · ×2 files · ×3 uses

```ts
export async function refreshProviderUsage(): Promise<void>
```

Read usage past the server's cache into `providerUsageResource`.

<a id="interface-refreshRootTree"></a>

**`refreshRootTree`** · `src/frontend/lib/client/state/resources.ts:169-171` · function · ×2 files · ×3 uses

```ts
export async function refreshRootTree(): Promise<void>
```

Read the file mount tree again, after this device mounted, unmounted or changed files on disk.

<a id="interface-revalidateMounts"></a>

**`revalidateMounts`** · `src/frontend/lib/client/state/resources.ts:192-194` · function · ×2 files · ×4 uses

```ts
export function revalidateMounts(): void
```

Read every loaded mount tree and every mount's loaded worktrees again.

<a id="interface-forgetProjectDocuments"></a>

**`forgetProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:163-166` · function · ×1 files · ×2 uses

```ts
export function forgetProjectDocuments(slug: string): void
```

Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away.

<a id="interface-historiesResource"></a>

**`historiesResource`** · `src/frontend/lib/client/state/resources.ts:144-147` · constant · ×1 files · ×2 uses

```ts
export const historiesResource
```

Every chat history file and the branch metadata of each, read together.

<a id="interface-loadBackendConfigAtStart"></a>

**`loadBackendConfigAtStart`** · `src/frontend/lib/client/state/resources.ts:37-43` · function · ×1 files · ×1 uses

```ts
export function loadBackendConfigAtStart(): () => void
```

Load the config for a page without a `SettingsProvider`, again until it is read; a refused login (401, 403) is not
repeated. Returns the stop.

<a id="interface-pluginsResource"></a>

**`pluginsResource`** · `src/frontend/lib/client/state/resources.ts:63` · constant · ×1 files · ×2 uses

```ts
export const pluginsResource
```

The plugins of every project that has one, by project slug; their folders change without an event.

<a id="interface-previewModelsResource"></a>

**`previewModelsResource`** · `src/frontend/lib/client/state/resources.ts:29` · constant · ×1 files · ×2 uses

```ts
export const previewModelsResource
```

What a preview's model calls run on, null outside a preview.

<a id="interface-providerUsageResource"></a>

**`providerUsageResource`** · `src/frontend/lib/client/state/resources.ts:83` · constant · ×1 files · ×2 uses

```ts
export const providerUsageResource: Resource<ProviderUsageState>
```

<a id="interface-reasoningLevelsResource"></a>

**`reasoningLevelsResource`** · `src/frontend/lib/client/state/resources.ts:60` · constant · ×1 files · ×1 uses

```ts
export const reasoningLevelsResource
```

Reasoning levels a model accepts, `[]` when it cannot reason.

<a id="interface-refreshDocumentLists"></a>

**`refreshDocumentLists`** · `src/frontend/lib/client/state/resources.ts:158-160` · function · ×1 files · ×1 uses

```ts
export async function refreshDocumentLists(): Promise<void>
```

Read every document list again, after a change that can reach any project's list.

<a id="interface-revalidateCheckout"></a>

**`revalidateCheckout`** · `src/frontend/lib/client/state/resources.ts:186-189` · function · ×1 files · ×1 uses

```ts
export function revalidateCheckout(mount: string, checkout: string): void
```

Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs a git status.

<a id="interface-revalidateOnActivation"></a>

**`revalidateOnActivation`** · `src/frontend/lib/client/state/resources.ts:177-183` · function · ×1 files · ×1 uses

```ts
export function revalidateOnActivation(): void
```

Read again what can change without a change event, for a tab that comes to the front: project lists and architectures
that show files on disk, plugins, and every value whose latest re-read failed.

<a id="interface-templateSetsResource"></a>

**`templateSetsResource`** · `src/frontend/lib/client/state/resources.ts:135` · constant · ×1 files · ×1 uses

```ts
export const templateSetsResource
```

The LaTeX template sets a new file can start from.

<a id="interface-worktreesKey"></a>

**`worktreesKey`** · `src/frontend/lib/client/state/resources.ts:126` · constant · ×1 files · ×2 uses

```ts
export const worktreesKey
```

The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too.

<a id="interface-worktreesResource"></a>

**`worktreesResource`** · `src/frontend/lib/client/state/resources.ts:129-132` · constant · ×1 files · ×2 uses

```ts
export const worktreesResource
```

Worktrees of each mount, by `worktreesKey`.

<a id="interface-ProviderUsageState"></a>

**`ProviderUsageState`** · `src/frontend/lib/client/state/resources.ts:69-72` · interface · ×0 files · ×0 uses

```ts
export interface ProviderUsageState
```

Subscription usage of the logins that have limits, null before the first read answered, and whether the latest read failed.
