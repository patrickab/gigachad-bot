// Shows a thread workspace's preview: its frame once it runs, else its state with a start button and what went wrong. Above either stands the
// notice about data that was replaced, and a preview with a copy of the development data can get a fresh one.
"use client"

import { useLayoutEffect, useRef, useState, type ReactNode } from "react"
import { DatabaseBackup } from "lucide-react"
import { AppPreviewFrame } from "@/components/content/AppPreviewFrame"
import { PRIMARY_BUTTON_CLASS, QUIET_BUTTON_CLASS } from "@/components/ui/controlClasses"
import { ConfirmDialog } from "@/components/ui/Dialog"
import { ErrorText } from "@/components/ui/ErrorText"
import type { WorkspacePreview } from "@/lib/domain/threads"
import { usePreviewPick, type PickedElement, type PickRequest } from "./previewPick"
import type { PageCopy, PreviewStart } from "./useWorkspacePreview"

/** The preview gate's page that writes a copied `sessionStorage`, which only a page of the gate's origin can, and then goes on to the preview. */
const COPY_PATH = "/preview-copy"
/** How long the copy page may take to ask for the state before the preview is loaded without it, as a gate without that page never asks. */
const COPY_TIMEOUT_MS = 5_000
const ERROR_LOG_CLASS = "max-h-64 max-w-full overflow-auto whitespace-pre-wrap break-words text-left font-mono text-[11px] text-danger scrollbar-thin"

export interface PreviewActions extends PreviewStart {
  /** Stop the preview, which closes its tab. */
  close: () => void
  /** Changes when the user opened the preview: its tab comes to the front. */
  revealKey: string | null
  /** Null when the repo does not offer the preview as the app. */
  openApp: (() => void) | null
  /** Hand an element the user pointed at to the composer. */
  onPicked: (element: PickedElement) => void
}

export interface PreviewProps {
  preview: WorkspacePreview
  actions: PreviewActions
}

export function Centered({ children }: { children: ReactNode }) {
  return <div className="flex h-full flex-col items-center justify-center gap-3 px-6 text-center text-xs text-ink-faint">{children}</div>
}

function StartButton({ actions }: { actions: PreviewStart }) {
  return <button type="button" disabled={actions.isStarting} onClick={actions.start} className={PRIMARY_BUTTON_CLASS}>Start preview</button>
}

/** Asks before the preview's data is replaced; `dialog` belongs beside the control that calls `ask`. */
export function useDataReplacement(actions: PreviewStart): { ask: () => void; dialog: ReactNode } {
  const [isAsking, setAsking] = useState(false)
  const replace = () => {
    setAsking(false)
    actions.replaceData()
  }
  // topLayer: the preview shown as the app lies above every dialog
  const dialog = (
    <ConfirmDialog open={isAsking} topLayer icon={DatabaseBackup} title="Replace the preview's data?" confirmLabel="Replace data"
      body="The preview restarts on a fresh copy of the development data. Everything entered in it is lost."
      onConfirm={replace} onCancel={() => setAsking(false)} />
  )
  return { ask: () => setAsking(true), dialog }
}

export function isFramed(preview: WorkspacePreview): boolean {
  return preview.state !== "starting" && preview.state !== "stopped" && preview.state !== "failed" && preview.url !== null
}

/** The frame at `url`, first loaded with the state of `copy`. */
function PreviewFrame({ url, copy, pick }: { url: string; copy: PageCopy | null; pick: PickRequest | null }) {
  const frame = useRef<HTMLIFrameElement>(null)
  const [src, setSrc] = useState(() => (copy && !copy.isTaken ? new URL(COPY_PATH, url).href : url))
  // Listening before the frame can load, so its first message is never missed
  useLayoutEffect(() => {
    if (!copy || copy.isTaken) return
    const gate = new URL(url).origin
    const hand = ({ source, origin, data }: MessageEvent) => {
      if (copy.isTaken || source !== frame.current?.contentWindow || origin !== gate || data?.type !== "gigachad.preview-copy-ready") return
      copy.isTaken = true
      clearTimeout(timeout)
      frame.current?.contentWindow?.postMessage({ type: "gigachad.preview-copy", url, session: copy.session }, gate)
    }
    const timeout = setTimeout(() => {
      copy.isTaken = true
      setSrc(url)
    }, COPY_TIMEOUT_MS)
    window.addEventListener("message", hand)
    return () => {
      clearTimeout(timeout)
      window.removeEventListener("message", hand)
    }
  }, [copy, url])
  usePreviewPick(frame, url, pick)
  return <AppPreviewFrame ref={frame} title="Workspace preview" src={src} />
}

function FailedPreview({ preview, actions }: { preview: WorkspacePreview; actions: PreviewStart }) {
  const replacement = useDataReplacement(actions)
  return (
    <Centered>
      <span role="status">The preview failed</span>
      <pre aria-label="Preview error" className={ERROR_LOG_CLASS}>{preview.error ?? "The preview failed to start"}</pre>
      <div className="flex flex-wrap items-center justify-center gap-2">
        <StartButton actions={actions} />
        {preview.copies_data && <button type="button" disabled={actions.isStarting} onClick={replacement.ask} className={QUIET_BUTTON_CLASS}>Start with fresh data</button>}
      </div>
      <ErrorText>{actions.error}</ErrorText>
      {replacement.dialog}
    </Centered>
  )
}

interface PreviewBodyProps {
  preview: WorkspacePreview
  actions: PreviewStart
  /** A new one loads the frame again. */
  reloadRound?: number
  /** Set while the user points at an element of the page. */
  pick?: PickRequest | null
}

export function PreviewBody(props: PreviewBodyProps) {
  const notice = props.preview.data_notice
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {notice && <p className="max-h-24 shrink-0 overflow-auto break-words px-3 py-1 text-[11px] text-ink-subtle scrollbar-thin">{notice}</p>}
      <PreviewState {...props} />
    </div>
  )
}

function PreviewState({ preview, actions, reloadRound = 0, pick = null }: PreviewBodyProps) {
  if (preview.state === "starting" || actions.isReplacingData) {
    return (
      <Centered>
        <span role="status">Starting the preview</span>
        {preview.error && !actions.isReplacingData && <pre aria-label="Preview error" className={ERROR_LOG_CLASS}>{preview.error}</pre>}
        <ErrorText>{actions.error}</ErrorText>
      </Centered>
    )
  }
  if (preview.state === "stopped") {
    return (
      <Centered>
        <span role="status">The preview is stopped</span>
        <StartButton actions={actions} />
        <ErrorText>{actions.error}</ErrorText>
      </Centered>
    )
  }
  if (preview.state === "failed" || preview.url === null) {
    return <FailedPreview preview={preview} actions={actions} />
  }
  return (
    <>
      <ErrorText className="shrink-0 px-3 py-1">{actions.error}</ErrorText>
      {preview.error && (
        <details className="shrink-0 px-3 py-1 text-[11px] text-ink-faint">
          <summary className="cursor-pointer">Restarted after a crash</summary>
          <pre aria-label="Preview error" className={ERROR_LOG_CLASS}>{preview.error}</pre>
        </details>
      )}
      <PreviewFrame key={`${preview.url}#${reloadRound}`} url={preview.url} copy={actions.pageCopy} pick={pick} />
    </>
  )
}
