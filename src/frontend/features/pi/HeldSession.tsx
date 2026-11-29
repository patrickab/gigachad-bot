"use client"

import { useMemo, type ReactNode } from "react"
import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { useOpenFile } from "@/features/editor/FilePanel"
import { ComposerDock, useComposerDock } from "@/features/chat/ComposerDock"
import type { Notice } from "./liveSession"
import { PiComposer } from "./PiComposer"
import { PiRepoLabel } from "./PiTopBar"
import { PiTranscript } from "./PiTranscript"
import { useSessionFile } from "./useSessionFile"

const EMPTY_QUEUE = { steering: [], followUp: [] }

/** A session another Pi process holds, read-only: its file's transcript, followed, over a disabled composer that offers to open it here. */
export function HeldSession({ sessionId, cwd, repo, topBar, stillHeld, opening, onOpenHere }: {
  sessionId: string
  cwd: string
  repo: string
  /** The tab's top bar. */
  topBar: ReactNode
  /** The last "Open here" was answered held again. */
  stillHeld: boolean
  /** A retry is on its way. */
  opening: boolean
  onOpenHere: () => void
}) {
  const openFile = useOpenFile()
  const fileLinks = useMemo<FileLinks>(() => ({ base: cwd, open: openFile }), [cwd, openFile])
  const { transcript, error } = useSessionFile(sessionId)
  const dock = useComposerDock(false)
  const { mountColumn } = dock

  const held: Notice = {
    id: "held",
    text: stillHeld ? "This session is still open in another Pi process" : "This session is open in another Pi process",
    tone: "info",
    action: { label: "Open here", run: onOpenHere, disabled: opening },
  }
  const notices: Notice[] = error ? [{ id: "read", text: error, tone: "error" }, held] : [held]

  return (
    <section ref={mountColumn} className="relative flex min-h-0 min-w-0 flex-1 flex-col">
      {topBar}
      {transcript && <PiTranscript transcript={transcript} fileLinks={fileLinks} paddingBottom={dock.paddingBottom} readOnly />}
      <ComposerDock dock={dock}>
        <PiComposer
          sessionKey={sessionId}
          files={{ repo }}
          running={false}
          disabled
          commands={[]}
          dialog={undefined}
          queue={EMPTY_QUEUE}
          notices={notices}
          statusLines={{}}
          editorText={null}
          leading={<PiRepoLabel repo={repo} />}
          onSubmit={() => {}}
          onAbort={async () => []}
          onAnswerDialog={() => {}}
        />
      </ComposerDock>
    </section>
  )
}
