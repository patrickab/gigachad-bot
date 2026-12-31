// Asks a thread `/btw` side questions in hidden forks of it, so the thread stays untouched, and gives the file panel's tab that shows them.
"use client"

import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react"
import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { useAreReadsDue } from "@/contexts/FirstPaintContext"
import { useOpenFile, useRevealPanelTab } from "@/features/editor/FilePanel"
import {
  liveThread, type OutgoingImage, type ThreadSummary, type Transcript, deleteThread, fetchSideQuestions, interruptThread,
  postSideQuestion, sendToThread,
} from "@/lib/client"
import { useThreadSelector } from "@/features/threads/useThread"
import { BTW_TAB_ID, BtwTab, type BtwActions } from "./BtwPanel"
import { parseSideQuestion, sideQuestionText, sideQuestionThread, type BtwThread } from "./btw"
import { describeError } from "@/lib/utils"

export interface ThreadSideQuestion {
  /** Takes a `/btw <question>` composer text and its images, any other text is ignored; rejects when the question did not reach its fork. */
  onSideQuestion: (text: string, images: OutgoingImage[]) => Promise<void>
  /** The side-question tab of the file panel, null while there is none. */
  panel: ReactNode | null
}

/** What only this view knows: per fork the question just asked (shown until the fork's transcript holds it) and why its last action failed. */
interface LocalState { askedQuestions: Record<string, string>; failures: Record<string, string> }

/** The forks of one thread, and why those from before could not be read. */
interface ForksRead { threadId: string; forks: ThreadSummary[]; error: string | null }

const NO_LOCAL_STATE: LocalState = { askedQuestions: {}, failures: {} }
const selectCwd = (state: { summary: ThreadSummary | null }) => state.summary?.cwd ?? null

/** The live transcripts of `threadIds`. */
function useTranscripts(threadIds: readonly string[]): ReadonlyMap<string, Transcript> {
  const [transcripts, setTranscripts] = useState<ReadonlyMap<string, Transcript>>(new Map())
  useEffect(() => {
    const lives = threadIds.map((threadId) => [threadId, liveThread(threadId)] as const)
    const read = () => setTranscripts(new Map(lives.map(([threadId, live]) => [threadId, live.store.get().thread.transcript])))
    const releases = lives.flatMap(([, live]) => [live.attach(), live.store.subscribe(read)])
    read()
    return () => releases.forEach((release) => release())
  }, [threadIds])
  return transcripts
}

export function useThreadSideQuestion(threadId: string): ThreadSideQuestion {
  const [read, setRead] = useState<ForksRead>({ threadId, forks: [], error: null })
  // After a thread switch the previous thread's forks go at once, not only when the new ones are read
  if (read.threadId !== threadId) setRead({ threadId, forks: [], error: null })
  const [local, setLocal] = useState<LocalState>(NO_LOCAL_STATE)
  const { forks, error: readError } = read
  const forkIds = useMemo(() => forks.map((fork) => fork.threadId), [forks])
  const transcripts = useTranscripts(forkIds)
  const cwd = useThreadSelector(threadId, selectCwd)
  const openFile = useOpenFile()
  const revealPanelTab = useRevealPanelTab()

  const areReadsDue = useAreReadsDue()
  useEffect(() => {
    if (!areReadsDue) return
    const controller = new AbortController()
    fetchSideQuestions(threadId, controller.signal).then(
      (listed) => setRead((previous) => {
        // Asked while the list was read
        const newForks = previous.forks.filter((fork) => !listed.some(({ threadId: listedId }) => listedId === fork.threadId))
        return { ...previous, forks: [...listed, ...newForks] }
      }),
      (reason: unknown) => {
        if (!controller.signal.aborted) setRead((previous) => ({ ...previous, error: describeError(reason) }))
      },
    )
    return () => controller.abort()
  }, [threadId, areReadsDue])

  const setFailure = useCallback((forkId: string, reason: unknown) => {
    setLocal((previous) => ({ ...previous, failures: { ...previous.failures, [forkId]: describeError(reason) } }))
  }, [])

  const removeFork = useCallback((forkId: string) => {
    setRead((previous) => ({ ...previous, forks: previous.forks.filter((fork) => fork.threadId !== forkId) }))
  }, [])

  const followUp = useCallback((forkId: string, question: string) => {
    setLocal((previous) => ({
      ...previous, failures: Object.fromEntries(Object.entries(previous.failures).filter(([failedForkId]) => failedForkId !== forkId)),
    }))
    sendToThread(forkId, sideQuestionText(question), [], "prompt").catch((reason: unknown) => setFailure(forkId, reason))
  }, [setFailure])

  const onSideQuestion = useCallback(async (text: string, images: OutgoingImage[]) => {
    const question = parseSideQuestion(text)
    if (question === null) return
    const fork = await postSideQuestion(threadId)
    setRead((previous) => previous.threadId === threadId ? { ...previous, forks: [...previous.forks, fork] } : previous)
    setLocal((previous) => ({ ...previous, askedQuestions: { ...previous.askedQuestions, [fork.threadId]: question } }))
    revealPanelTab(BTW_TAB_ID, "user")
    try {
      await sendToThread(fork.threadId, sideQuestionText(question), images, "prompt")
    } catch (reason) {
      removeFork(fork.threadId)
      // A failed delete goes unshown: the fork left behind is in no list and shows nothing without a question
      deleteThread(fork.threadId).catch(() => {})
      throw reason
    }
  }, [threadId, removeFork, revealPanelTab])

  const actions = useMemo<BtwActions>(() => ({
    followUp,
    cancel: (forkId) => void interruptThread(forkId).catch((reason: unknown) => setFailure(forkId, reason)),
    dismiss: (forkId) => void deleteThread(forkId).then(() => removeFork(forkId), (reason: unknown) => setFailure(forkId, reason)),
    dismissReadError: () => setRead((previous) => ({ ...previous, error: null })),
  }), [followUp, removeFork, setFailure])

  const threads = forks
    .map((fork) => sideQuestionThread(fork, transcripts.get(fork.threadId), local.askedQuestions[fork.threadId], local.failures[fork.threadId]))
    .filter((thread): thread is BtwThread => thread !== null)
    .sort((first, second) => first.createdAt.localeCompare(second.createdAt))
  const fileLinks = useMemo<FileLinks | undefined>(() => (cwd === null ? undefined : { base: cwd, open: openFile }), [cwd, openFile])
  const hasPanel = threads.length > 0 || readError !== null
  const panel = hasPanel ? <BtwTab threads={threads} readError={readError} actions={actions} fileLinks={fileLinks} /> : null
  return { onSideQuestion, panel }
}
