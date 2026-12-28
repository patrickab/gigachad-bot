// A chat's mounted-file picker: a picked file opens in the tab of an empty chat, else it is staged on the composer.
"use client"

import { useCallback, useState, type RefObject } from "react"
import { useResource } from "@/hooks/useResource"
import type { ChatInputHandle } from "@/features/conversation/composer/ChatInput"
import { attachToComposer } from "@/features/chat/attachToComposer"
import { listRootFiles, fileRootsEnabledResource } from "@/lib/client"
import type { RootFile } from "@/lib/domain/files"
import type { WorkspaceItem } from "@/contexts/TabContext"
import { describeError } from "@/lib/utils"

/** `files` is null until the picker first opens: listing walks every root. */
type RootFiles = { enabled: boolean; files: RootFile[] | null }

// Shown by any tab's picker while the roots are walked anew
let lastListed: RootFile[] | null = null

/** `tell` sets the composer's notice, an empty one clears it. */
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
