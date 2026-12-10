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

/** Why pi-host did not open a session another Pi process holds: `held` before a take-over was asked, the others after. */
export const HELD_REFUSALS = ["held", "holder_running", "holder_unknown", "holder_alive"] as const
export type HeldRefusal = (typeof HELD_REFUSALS)[number]

const REFUSAL_TEXT: Record<HeldRefusal, string> = {
  held: "This session is open in another Pi process. Opening it here ends that process",
  holder_running: "The other Pi process is in the middle of a turn: open it here once it is idle",
  holder_unknown: "The other Pi process was started before take-over existed: quit it there, then open the session here",
  holder_alive: "The other Pi process did not exit: quit it there, then open the session here",
}

/**
 * A session another Pi process holds, read-only: its file's transcript, followed, over a disabled composer that offers
 * to open it here, which ends that process when it is idle.
 */
export function HeldSession({ sessionId, cwd, repo, topBar, refusal, opening, onOpenHere }: {
  sessionId: string
  cwd: string
  repo: string
  /** The tab's top bar. */
  topBar: ReactNode
  /** Why the last resume or "Open here" was refused. */
  refusal: HeldRefusal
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
    text: REFUSAL_TEXT[refusal],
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
