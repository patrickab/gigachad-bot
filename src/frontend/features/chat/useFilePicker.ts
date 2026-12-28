// The mounted-file picker of a chat: listing the roots, opening a picked file in the tab of an empty chat, else staging it.
// A failed listing or attach is told as the composer's notice.
"use client"

import { useCallback, useState, type RefObject } from "react"
import { useResource } from "@/hooks/useResource"
import type { ChatInputHandle } from "@/features/conversation/composer/ChatInput"
import { attachToComposer } from "@/features/chat/attachToComposer"
import { listRootFiles, fileRootsEnabledResource } from "@/lib/client"
import type { RootFile } from "@/lib/domain/files"
import type { WorkspaceItem } from "@/contexts/TabContext"
import { describeError } from "@/lib/utils"

/** `files` is null until the picker first opens: listing walks every root, startup only needs `enabled`. */
type RootFiles = { enabled: boolean; files: RootFile[] | null }

/** The last listing of any tab: a picker opens with it while the roots are walked anew. */
let lastListed: RootFile[] | null = null

/** Own the mounted-file picker: the root file listing, opening in an empty chat, and staging on the composer otherwise. `tell` sets the composer's notice, empty clears it. */
export function useFilePicker({ hasMessages, chatInputRef, track, tell, onOpenItem }: {
  hasMessages: boolean
  chatInputRef: RefObject<ChatInputHandle | null>
  track: <T>(work: () => Promise<T>) => Promise<T>
  tell: (notice: string) => void
  onOpenItem: (item: WorkspaceItem) => void
}) {
  const enabled = useResource("Root files", fileRootsEnabledResource) ?? false
  const [files, setFiles] = useState<RootFile[] | null>(null)
  const [filePickerOpen, setFilePickerOpen] = useState(false)
  const rootFiles: RootFiles = { enabled, files }

  const openFilePicker = useCallback(() => {
    setFilePickerOpen(true)
    tell("")
    setFiles((shown) => lastListed ?? shown)
    // Load on open, so the listing reflects file root changes without walking every root at startup.
    listRootFiles().then((listing) => {
      fileRootsEnabledResource.set(listing.enabled)
      lastListed = listing.files
      setFiles(listing.files)
    }).catch((reason) => {
      // Without an earlier listing the picker would load forever, in front of the notice
      if (!lastListed) setFilePickerOpen(false)
      tell(`Could not list the mounted files: ${describeError(reason)}`)
    })
  }, [tell])

  const handleFileSelect = useCallback(async (path: string) => {
    setFilePickerOpen(false)
    // Empty chat → open the file; active conversation → stage a live reference on the chat input (the *next*
    // message), not the already-sent latest message.
    if (hasMessages) await attachToComposer(chatInputRef, track, path, tell)
    else onOpenItem({ kind: "document", path, projectSlug: null })
  }, [hasMessages, chatInputRef, track, tell, onOpenItem])

  return {
    rootFiles,
    filePickerOpen,
    setFilePickerOpen,
    openFilePicker,
    handleFileSelect,
  }
}
