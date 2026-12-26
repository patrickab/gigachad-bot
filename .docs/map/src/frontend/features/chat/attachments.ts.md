# `src/frontend/features/chat/attachments.ts`

The chat's side of attachments: what the model reads of them, their URLs, the request and deleting uploads.

An attachment is either an upload copied into the chat or a live reference to an app document or a file on disk (it has a `vaultPath`). These functions turn a chat's attachments into the model's request, patch re-read references into its messages and delete the upload of a removed one; re-reading a reference and saving an edit to it are in `features/conversation/attachments.ts`, shared with agent threads.

Consumes:
- Attachment and message records of saved chats
- An injected parser that extracts text from uploaded files and marks those whose extraction failed
- Re-read references from `features/conversation/attachments.ts`, and deletion of uploads and reading of stored plot figures through the API client

Provides:
- The hidden text put ahead of the prompt for active text attachments
- A complete chat request with parsed files and active images, or a rejection when the parser fails, an upload's extraction is marked failed, or an active reference without text carries a failed extraction
- Re-read references patched into every message that names them, with its hidden text rebuilt
- Deletion of a removed attachment's upload, only when the open chat owns it
- Documents made from a tool call's diagram, mind map or plot; a plot kept as an asset is fetched first

Invariants:
- A message's `hiddenContent` is rebuilt with every change to its attachments, else the model reads stale text
- Extracted text (`parsedMd`) wins over `content`
- Naming images in a request and switching the sent ones off go by the same identity
- A removal deletes no file for a live reference or for an upload whose URL names another chat: a branch shows its parent's uploads

Facts:
- `hiddenContent` is stored in the saved chat beside the attachment text it repeats
- An uploaded image is named in a request by the storage key in its URL, as names like `img-01.png` repeat in every chat; without an upload URL it goes by its bare name
- The chat id in the URL decides who owns an upload; the project slug does not, as it goes stale with a project rename or a move of the chat
- An own upload is deleted under the URL's project first, and under the open project only after a 404: a moved chat can hold two files of one name in two projects
- An image that is a live reference is left out of the request and stays switched on: the chat route takes uploads only
- A loaded attachment of an app document takes its URL from `vaultPath`: a project rename rewrites that key but leaves the stored URL on the old one
- Uploads, files on disk and library PDFs keep their stored URL: a missing PDF's URL names its library copy while `vaultPath` still names the lost file
- Stored URLs are absolute against the origin of the upload, so only their path is trusted and rebased onto the current API
- Images are switched off once sent; text attachments stay active
- An uploaded PDF without text is parsed at send unless its extraction was declined; a referenced PDF is not, so its `extractionFailed` comes from the attach or the latest re-read

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/features/conversation/attachments.ts`](../conversation/attachments.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/toolCalls.ts`](../../lib/toolCalls.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](ChatContainer.tsx.md)
- [`src/frontend/features/chat/chatStore.ts`](chatStore.ts.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](useChatPersistence.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](useChatTurns.ts.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../mobile/chat/useChatSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`buildAttachedSend`](#interface-buildAttachedSend) | function | ×2 | ×2 | Pure attachment-intake transform: parses unparsed non-image attachments (via injected `parse`), merges results back,… | `src/frontend/features/chat/attachments.ts:198-225` |
| [`deactivateSentImages`](#interface-deactivateSentImages) | function | ×2 | ×2 | Switch off the images a request named in its `img_paths`. | `src/frontend/features/chat/attachments.ts:228-244` |
| [`findAttachment`](#interface-findAttachment) | function | ×2 | ×4 | The attachment of `msg` named `name`, if any. | `src/frontend/features/chat/attachments.ts:93-95` |
| [`normalizeMessageAttachments`](#interface-normalizeMessageAttachments) | function | ×2 | ×2 |  | `src/frontend/features/chat/attachments.ts:69-72` |
| [`withAttachments`](#interface-withAttachments) | function | ×2 | ×3 | Replace a message's attachments and rebuild the model-facing `hiddenContent` from them. | `src/frontend/features/chat/attachments.ts:88-90` |
| [`applyReferenceReads`](#interface-applyReferenceReads) | function | ×1 | ×2 | `messages` with every reference in `reads` updated and the text the model reads rebuilt. Untouched messages keep their… | `src/frontend/features/chat/attachments.ts:158-163` |
| [`collectActiveImagePaths`](#interface-collectActiveImagePaths) | function | ×1 | ×1 | The `img_paths` of every image switched on in `messages`. | `src/frontend/features/chat/attachments.ts:132-134` |
| [`deleteOwnUpload`](#interface-deleteOwnUpload) | function | ×1 | ×1 | Delete the stored upload of an attachment removed from chat `chatId`, if that chat owns it. | `src/frontend/features/chat/attachments.ts:175-192` |
| [`toolArtifactDocument`](#interface-toolArtifactDocument) | function | ×1 | ×1 | Turn a renderable chat-tool result into a normal document for later reuse. | `src/frontend/features/chat/attachments.ts:22-38` |
| [`withAttachment`](#interface-withAttachment) | function | ×1 | ×3 | `msg` with its attachment `name` replaced by `update(attachment)` (null drops it) and `hiddenContent` rebuilt; null… | `src/frontend/features/chat/attachments.ts:98-101` |
| [`buildHiddenContent`](#interface-buildHiddenContent) | function | ×0 | ×0 |  | `src/frontend/features/chat/attachments.ts:74-85` |
| [`composeUserMessage`](#interface-composeUserMessage) | function | ×0 | ×0 | The text the model receives for a user turn: attached-file content ahead of the prompt, with a default prompt for… | `src/frontend/features/chat/attachments.ts:106-109` |
| [`normalizeAttachment`](#interface-normalizeAttachment) | function | ×0 | ×0 |  | `src/frontend/features/chat/attachments.ts:61-67` |
| [`withParsedAttachments`](#interface-withParsedAttachments) | function | ×0 | ×0 | Parse the uploaded non-image attachments that carry no text yet (PDFs, unless declined) and merge the markdown in. | `src/frontend/features/chat/attachments.ts:143-155` |

<a id="interface-buildAttachedSend"></a>

**`buildAttachedSend`** · `src/frontend/features/chat/attachments.ts:198-225` · function · ×2 files · ×2 uses

```ts
export async function buildAttachedSend(
  opts: {
    text: string
    attachments: Attachment[] // already marked active
    priorMessages: Message[]
    chatId: string
    slug: string | null
    baseParams: Omit<ChatRequest, "chat_id" | "user_msg" | "img_paths" | "project_slug">
  },
  parse: ParseAttachments,
): Promise<{ enriched: Attachment[]; request: ChatRequest }>
```

Pure attachment-intake transform: parses unparsed non-image attachments (via injected
`parse`), merges results back, and assembles the ChatRequest with prior + new image
paths. The optimistic placeholder and post-parse patch stay in the caller. Throws if
`parse` throws or an extraction failed, and the caller renders the failure.

<a id="interface-deactivateSentImages"></a>

**`deactivateSentImages`** · `src/frontend/features/chat/attachments.ts:228-244` · function · ×2 files · ×2 uses

```ts
export function deactivateSentImages(messages: Message[], sentPaths: string[]): Message[]
```

Switch off the images a request named in its `img_paths`.

<a id="interface-findAttachment"></a>

**`findAttachment`** · `src/frontend/features/chat/attachments.ts:93-95` · function · ×2 files · ×4 uses

```ts
export function findAttachment(msg: Message | undefined, name: string): Attachment | undefined
```

The attachment of `msg` named `name`, if any.

<a id="interface-normalizeMessageAttachments"></a>

**`normalizeMessageAttachments`** · `src/frontend/features/chat/attachments.ts:69-72` · function · ×2 files · ×2 uses

```ts
export function normalizeMessageAttachments(msg: Message, chatId: string | null, slug: string | null): Message
```

<a id="interface-withAttachments"></a>

**`withAttachments`** · `src/frontend/features/chat/attachments.ts:88-90` · function · ×2 files · ×3 uses

```ts
export function withAttachments(msg: Message, attachments: Attachment[]): Message
```

Replace a message's attachments and rebuild the model-facing `hiddenContent` from them.

<a id="interface-applyReferenceReads"></a>

**`applyReferenceReads`** · `src/frontend/features/chat/attachments.ts:158-163` · function · ×1 files · ×2 uses

```ts
export function applyReferenceReads(messages: Message[], reads: ReferenceReads): Message[]
```

`messages` with every reference in `reads` updated and the text the model reads rebuilt. Untouched messages keep their identity.

<a id="interface-collectActiveImagePaths"></a>

**`collectActiveImagePaths`** · `src/frontend/features/chat/attachments.ts:132-134` · function · ×1 files · ×1 uses

```ts
export function collectActiveImagePaths(messages: Message[]): string[]
```

The `img_paths` of every image switched on in `messages`.

<a id="interface-deleteOwnUpload"></a>

**`deleteOwnUpload`** · `src/frontend/features/chat/attachments.ts:175-192` · function · ×1 files · ×1 uses

```ts
export async function deleteOwnUpload(attachment: Attachment, chatId: string, projectSlug: string | null): Promise<void>
```

Delete the stored upload of an attachment removed from chat `chatId`, if that chat owns it.

- An upload of another chat (a branch shows its parent's) and the source of a live reference stay
- Without an upload URL the attachment is the chat's own upload of that name
- The URL's project comes first: a moved chat's uploads stay there, and the open project can hold another file of that name
- A renamed project took its uploads along, so one missing under the URL's project is deleted under `projectSlug`

<a id="interface-toolArtifactDocument"></a>

**`toolArtifactDocument`** · `src/frontend/features/chat/attachments.ts:22-38` · function · ×1 files · ×1 uses

```ts
export async function toolArtifactDocument(call: ToolCallRecord): Promise<ToolArtifactDocument | null>
```

Turn a renderable chat-tool result into a normal document for later reuse.

<a id="interface-withAttachment"></a>

**`withAttachment`** · `src/frontend/features/chat/attachments.ts:98-101` · function · ×1 files · ×3 uses

```ts
export function withAttachment(msg: Message, name: string, update: (attachment: Attachment) => Attachment | null): Message | null
```

`msg` with its attachment `name` replaced by `update(attachment)` (null drops it) and `hiddenContent` rebuilt; null when `msg` has no attachments.

<a id="interface-buildHiddenContent"></a>

**`buildHiddenContent`** · `src/frontend/features/chat/attachments.ts:74-85` · function · ×0 files · ×0 uses

```ts
export function buildHiddenContent(attachments: Attachment[]): string
```

<a id="interface-composeUserMessage"></a>

**`composeUserMessage`** · `src/frontend/features/chat/attachments.ts:106-109` · function · ×0 files · ×0 uses

```ts
export function composeUserMessage(text: string, hiddenContent = ""): string
```

The text the model receives for a user turn: attached-file content ahead of the prompt, with a default prompt for attachment-only turns.

<a id="interface-normalizeAttachment"></a>

**`normalizeAttachment`** · `src/frontend/features/chat/attachments.ts:61-67` · function · ×0 files · ×0 uses

```ts
export function normalizeAttachment(a: Attachment, chatId: string | null, slug: string | null): Attachment
```

<a id="interface-withParsedAttachments"></a>

**`withParsedAttachments`** · `src/frontend/features/chat/attachments.ts:143-155` · function · ×0 files · ×0 uses

```ts
export async function withParsedAttachments(attachments: Attachment[], chatId: string, slug: string | null, parse: ParseAttachments): Promise<Attachment[]>
```

Parse the uploaded non-image attachments that carry no text yet (PDFs, unless declined) and merge the markdown in.

- Rejects when an extraction failed, of an upload or of an active reference, which its read reports and is never parsed here
