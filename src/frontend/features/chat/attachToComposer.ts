// Stages a file on the chat composer as a live reference; a failed read is told as the composer's notice.
import type { RefObject } from "react"
import type { ChatInputHandle } from "@/features/conversation/composer/ChatInput"
import { attachReference } from "@/lib/client"
import { baseName } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"

/** What the reader is told when the file at `path` could not be attached. */
export const attachFailure = (path: string, cause: unknown) => `Could not attach ${baseName(path)}: ${errorMessage(cause, "unknown error")}`

/** Read `path` as a live reference (busy through `track`) and stage it on the composer. `tell` gets an empty notice first, and the cause when the read fails. */
export async function attachToComposer(
  chatInputRef: RefObject<ChatInputHandle | null>,
  track: <T>(work: () => Promise<T>) => Promise<T>,
  path: string,
  tell: (notice: string) => void,
): Promise<void> {
  tell("")
  try {
    const attachment = await track(() => attachReference(path))
    chatInputRef.current?.addAttachment(attachment)
  } catch (cause) {
    tell(attachFailure(path, cause))
  }
}
