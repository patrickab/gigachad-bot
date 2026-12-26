// The mounted-file picker of a chat: listing the roots, opening a picked file in the tab of an empty chat, else staging it.
"use client"

import { useCallback, useState, type RefObject } from "react"
import { useResource } from "@/hooks/useResource"
import type { ChatInputHandle } from "@/features/conversation/composer/ChatInput"
import { attachToComposer } from "@/features/chat/attachToComposer"
import { listRootFiles, fileRootsEnabledResource } from "@/lib/client"
import type { RootFile } from "@/lib/domain/files"
import type { WorkspaceItem } from "@/contexts/TabContext"

/** `files` is null until the picker first opens: listing walks every root, startup only needs `enabled`. */
type RootFiles = { enabled: boolean; files: RootFile[] | null }

/** The last listing of any tab: a picker opens with it while the roots are walked anew. */
let lastListed: RootFile[] | null = null

/** Own the mounted-file picker: the root file listing, opening in an empty chat, and staging on the composer otherwise. */
export function useFilePicker({ hasMessages, chatInputRef, track, onOpenItem }: {
  hasMessages: boolean
  chatInputRef: RefObject<ChatInputHandle | null>
  track: <T>(work: () => Promise<T>) => Promise<T>
  onOpenItem: (item: WorkspaceItem) => void
}) {
  const enabled = useResource("Root files", fileRootsEnabledResource) ?? false
  const [files, setFiles] = useState<RootFile[] | null>(null)
  const [filePickerOpen, setFilePickerOpen] = useState(false)
  const rootFiles: RootFiles = { enabled, files }

  const openFilePicker = useCallback(() => {
    setFilePickerOpen(true)
    setFiles((shown) => lastListed ?? shown)
    // Load on open, so the listing reflects file root changes without walking every root at startup.
    listRootFiles().then((listing) => {
      fileRootsEnabledResource.set(listing.enabled)
      lastListed = listing.files
      setFiles(listing.files)
    }).catch(() => {})
  }, [])

  const handleFileSelect = useCallback(async (path: string) => {
    setFilePickerOpen(false)
    // Empty chat → open the file; active conversation → stage a live reference on the chat input (the *next*
    // message), not the already-sent latest message.
    if (hasMessages) await attachToComposer(chatInputRef, track, path)
    else onOpenItem({ kind: "document", path, projectSlug: null })
  }, [hasMessages, chatInputRef, track, onOpenItem])

  return {
    rootFiles,
    filePickerOpen,
    setFilePickerOpen,
    openFilePicker,
    handleFileSelect,
  }
}
