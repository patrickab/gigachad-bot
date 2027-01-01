// A thread's workspace in the agent tab: its controls for the composer row and the `Diff` tab of the file panel, where a review of the changes goes to the agent.
// The diff is that of the thread's branch, without an open worktree the uncommitted changes of the checkout it works in.
"use client"

import { GitCompare } from "lucide-react"
import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { PinnedPanel, usePanelTabShown, usePanelView } from "@/features/editor/FilePanel"
import { ReviewButton } from "@/features/editor/diff/ReviewAnnotations"
import { LazyBranchDiff, LazyDiffViewer } from "@/features/editor/diff/LazyDiffViewer"
import { useReviewNotes } from "@/features/editor/diff/review"
import { saveOpenDocument } from "@/features/editor/openDocuments"
import { piSessionCheckout, usePiRepositoriesRead } from "@/features/threads/sessionCheckouts"
import { useBranchReview, useLiveBranchDiff } from "@/features/editor/diff/useBranchDiff"
import { useThreadSelector } from "@/features/threads/useThread"
import { isWorkspaceEnded, useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { readThreadWorkspaceDiff, sendToThread, type LiveThreadState } from "@/lib/client"
import { cancelInteraction, startInteraction } from "@/lib/perf"
import type { DiffStart } from "@/lib/domain/files"
import type { ThreadWorkspace as WorkspaceState } from "@/lib/domain/threads"
import { ThreadWorkspaceControls } from "./ThreadWorkspaceControls"

const DIFF_TAB_ID = "workspace-diff"

export interface ThreadWorkspace {
  /** The branch icon with the workspace's popover for the composer row. */
  controls: ReactNode
  /** The `Diff` pinned tab while open. */
  panel: ReactNode
}

const selectCwd = (state: LiveThreadState) => state.summary?.cwd ?? null
const selectIsRunning = (state: LiveThreadState) => state.summary?.status === "running"

/** Send `text` to the thread's agent: steering its running turn, else as a new prompt. */
function useSendToThread(threadId: string): (text: string) => Promise<void> {
  const isRunning = useThreadSelector(threadId, selectIsRunning)
  return useCallback((text: string) => sendToThread(threadId, text, [], isRunning ? "steer" : "prompt"), [threadId, isRunning])
}

interface DiffProps {
  threadId: string
  onClose: () => void
  isShown: boolean
}

/** What the session's own branch changed. */
function BranchDiff({ threadId, workspace, onClose, isShown }: DiffProps & { workspace: WorkspaceState }) {
  const send = useSendToThread(threadId)
  const [start, setStart] = useState<DiffStart>("target")
  const hasStart = Boolean(workspace.start_commit)
  const since = hasStart ? start : "target"
  const readDiff = useCallback(() => readThreadWorkspaceDiff(threadId, since), [threadId, since])
  const { files, error } = useLiveBranchDiff(readDiff, workspace.path, isShown)
  const review = useBranchReview(useReviewNotes(`workspace-diff:${threadId}`), files, { canSend: true, send })
  useEffect(() => {
    if (error) cancelInteraction("open_diff")
  }, [error])
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <ErrorText className="px-3 py-1">{error || review.sendError}</ErrorText>
      <div className="min-h-0 flex-1">
        <LazyBranchDiff
          files={files} root={workspace.branch} review={review} onClose={onClose} isShown={isShown}
          start={hasStart ? { value: start, onChange: setStart } : undefined}
          heading={`${workspace.branch} → ${workspace.target}`}
          headerAction={<ReviewButton label="Send review" count={review.notes.length} isBusy={review.sending} onClick={() => void review.send()} />}
        />
      </div>
    </div>
  )
}

/** Its own per session: others show the same checkout, and comments go to the agent they were written for. */
const checkoutDiffId = (threadId: string) => `checkout-diff:${threadId}`

/** The uncommitted changes of the checkout a session without a worktree of its own works in. */
function CheckoutDiff({ threadId, root, onEditingChange, onClose, isShown }: DiffProps & { root: string; onEditingChange: (isEditing: boolean) => void }) {
  const send = useSendToThread(threadId)
  return <LazyDiffViewer key={root} root={root} id={checkoutDiffId(threadId)} onEditingChange={onEditingChange} reviewer={{ canSend: true, send }} onClose={onClose} isShown={isShown} />
}

interface DiffTabProps {
  threadId: string
  openedCount: number
  /** The checkout whose diff has a file open in the editor. It stays shown, also when a worktree opens meanwhile: a switch would drop unsaved text. */
  editedCheckout: string | null
  onEditedCheckoutChange: (checkout: string | null) => void
  onClose: () => void
}

function DiffTab({ threadId, openedCount, editedCheckout, onEditedCheckoutChange, onClose }: DiffTabProps) {
  const { state } = useThreadWorkspaceState(threadId)
  const cwd = useThreadSelector(threadId, selectCwd)
  const { repositories, isSettled } = usePiRepositoriesRead()
  const isShown = usePanelTabShown(DIFF_TAB_ID)
  if (!state) return null
  const { workspace } = state
  const sessionCheckout = cwd !== null && isSettled ? piSessionCheckout({ cwd }, repositories) : null
  const checkout = editedCheckout ?? workspace?.repo ?? sessionCheckout
  const isBranchShown = editedCheckout === null && workspace && !isWorkspaceEnded(workspace)
  const shared = { threadId, onClose, isShown }
  return (
    <PinnedPanel id={DIFF_TAB_ID} label="Diff" icon={GitCompare} place="result" isCentered onClose={onClose} revealKey={String(openedCount)}>
      {isBranchShown ? <BranchDiff {...shared} workspace={workspace} />
        : checkout && <CheckoutDiff {...shared} root={checkout} onEditingChange={(isEditing) => onEditedCheckoutChange(isEditing ? checkout : null)} />}
    </PinnedPanel>
  )
}

export function useThreadWorkspace(threadId: string): ThreadWorkspace {
  // Null while the tab is closed; each new number brings it to the front
  const [openedCount, setOpenedCount] = useState<number | null>(null)
  const [editedCheckout, setEditedCheckout] = useState<string | null>(null)
  const openDiff = useCallback(() => setOpenedCount((count) => (count ?? 0) + 1), [])
  const dropDiff = useCallback(() => {
    cancelInteraction("open_diff")
    setOpenedCount(null)
    setEditedCheckout(null)
  }, [])
  const { isShown, close, toggle } = usePanelView(DIFF_TAB_ID, openDiff, dropDiff)
  const controls = useMemo(() => {
    // Closing ends the editor's session: what cannot be stored stays open
    const saveAndClose = async () => {
      if (await saveOpenDocument(checkoutDiffId(threadId))) close()
    }
    const toggleDiff = () => {
      const isClosingEdit = isShown && editedCheckout !== null
      if (isClosingEdit) return void saveAndClose()
      if (!isShown) startInteraction("open_diff")
      toggle()
    }
    return <ThreadWorkspaceControls threadId={threadId} onToggleDiff={toggleDiff} />
  }, [threadId, isShown, editedCheckout, close, toggle])
  const panel = openedCount === null ? null
    : <DiffTab threadId={threadId} openedCount={openedCount} editedCheckout={editedCheckout} onEditedCheckoutChange={setEditedCheckout} onClose={close} />
  return { controls, panel }
}
