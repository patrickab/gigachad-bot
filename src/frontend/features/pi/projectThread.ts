// The thread an overview of a project works with: the one in front while it belongs to the project, else none yet.
"use client"

import { useMemo } from "react"
import { useOpenItem } from "@/components/ui/snap-view/SnapContent"
import { fileItem, newPiItem } from "@/contexts/TabContext"
import { appendComposerDraft } from "@/features/conversation/composer/useComposerDraft"
import { piSessionFolder, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { useStore } from "@/hooks/useStore"
import { newThreadSessionKey, piDraftKey } from "./composerInput"
import { frontThread, type FrontThread } from "./frontThread"

/** `repo` is the project's checkout, null to follow the session in front. Null without a project and without a thread. Text for a project without its thread in front goes into a new session. */
export function useProjectThread(repo: string | null): FrontThread | null {
  const inFront = useStore(frontThread)
  const repositories = usePiRepositories()
  const openItem = useOpenItem()
  const unstarted = useMemo<FrontThread | null>(() => repo === null ? null : {
    tabId: null,
    threadId: null,
    isFactorySession: false,
    repo,
    insert: (text) => {
      appendComposerDraft(piDraftKey(newThreadSessionKey(repo)), text)
      openItem(newPiItem(repo, null), true)
    },
    openFile: (path) => openItem(fileItem(path, null), true),
  }, [repo, openItem])
  const isOfProject = inFront !== null && (repo === null || piSessionFolder({ cwd: inFront.repo }, repositories) === repo)
  return isOfProject ? inFront : unstarted
}
