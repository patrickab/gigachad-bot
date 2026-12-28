// Stages a file on the chat composer as a live reference.
import type { RefObject } from "react"
import type { ChatInputHandle } from "@/features/conversation/composer/ChatInput"
import { attachReference } from "@/lib/client"
import { baseName } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"

export const attachFailure = (path: string, cause: unknown) => `Could not attach ${baseName(path)}: ${errorMessage(cause, "unknown error")}`

/** `tell` gets an empty notice first, and the cause when the file cannot be read. */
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
