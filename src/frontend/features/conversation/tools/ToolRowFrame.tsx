// The frame of every tool call's row, state, header and collapsing details, and the text and collapsed view of a run's result.
"use client"

import { useId, useState, type MouseEvent, type ReactNode } from "react"
import { Check, ChevronDown, CircleAlert, CircleSlash, LoaderCircle, type LucideIcon } from "lucide-react"
import { WholeOutput } from "@/components/content/WholeOutput"
import { Collapse } from "@/components/ui/Collapse"
import { Disclosure } from "@/components/ui/Disclosure"
import { PairedResult } from "./DiffView"
import type { ToolCategory } from "./format"
import type { TextContent, ToolRun } from "./types"
import "./tools.css"

/** The result's text, null before there is one; a long one is shortened. */
export function runResultText(run: ToolRun | undefined): string | null {
  if (!run?.result) return null
  return run.result.content.filter((block): block is TextContent => block.type === "text").map((block) => block.text).join("\n")
}

export function RowDetails({ children }: { children: ReactNode }) {
  return <div className="space-y-1 px-2 py-1.5 text-[11px]">{children}</div>
}

/** A finished run's result, collapsed. */
export function ResultDisclosure({ run }: { run: ToolRun | undefined }) {
  const text = runResultText(run)
  if (text === null || run?.running) return null
  return (
    <Disclosure summary="Result">
      <WholeOutput text={text} shortened={run?.result?.shortened}>
        {(wholeText) => <PairedResult text={wholeText} isEmpty={text.trim() === ""} isError={run?.isError === true} />}
      </WholeOutput>
    </Disclosure>
  )
}

interface ToolRowFrameProps {
  run: ToolRun | undefined
  /** The call is still being written: it counts as running before it has a run. */
  streaming?: boolean
  icon: LucideIcon
  /** Colours the icon. */
  category?: ToolCategory
  name: string
  preview: string
  /** Makes the preview a button of its own, apart from the one that opens the row. */
  onPreviewClick?: () => void
  stages?: ReactNode
  /** The text and figures at the right. */
  trailing: ReactNode
  /** Without it the row holds this itself, closed at first. */
  open?: boolean
  onOpenChange?: (open: boolean) => void
  children: ReactNode
}

export function ToolRowFrame({ run, streaming = false, icon: Icon, category, name, preview, onPreviewClick, stages, trailing, open, onOpenChange, children }: ToolRowFrameProps) {
  const [ownOpen, setOwnOpen] = useState(false)
  const isOpen = open ?? ownOpen
  const isRunning = run?.running === true
  const isError = run?.isError === true
  const isDone = run !== undefined && !isRunning
  const status = isError ? "failed" : isDone ? "done" : isRunning || streaming ? "running" : "not run"
  // A call seen running draws its check when it ends; history shows the check at once
  const [ran, setRan] = useState(isRunning)
  if (isRunning && !ran) setRan(true)
  const detailsId = useId()

  const toggle = () => {
    setOwnOpen(!isOpen)
    onOpenChange?.(!isOpen)
  }
  const clickPreview = (event: MouseEvent) => {
    event.stopPropagation()
    onPreviewClick?.()
  }

  return (
    <div className="pi-activity-row" data-activity-operation="true" data-status={status}>
      {/* Clicks anywhere on the header toggle; the trigger button's own click (mouse or keyboard) bubbles here. */}
      <div className="pi-activity-row-header" onClick={toggle}>
        <button
          type="button"
          className="pi-activity-row-trigger"
          data-fill={onPreviewClick ? undefined : "true"}
          aria-expanded={isOpen}
          aria-controls={detailsId}
        >
          <span className="pi-activity-row-indicator" data-error={isError || undefined} aria-hidden>
            {isError ? (
              <CircleAlert size={12} strokeWidth={1.8} />
            ) : isDone ? (
              <Check size={12} strokeWidth={2} className={ran ? "pi-activity-row-check-draw" : undefined} />
            ) : status === "running" ? (
              <LoaderCircle size={12} strokeWidth={1.8} className="pi-activity-row-spinner" />
            ) : (
              <CircleSlash size={12} strokeWidth={1.8} className="pi-activity-row-idle" />
            )}
          </span>
          <span className="sr-only">{status}</span>
          <span className="pi-activity-tool-icon" data-category={category} aria-hidden>
            <Icon size={12} strokeWidth={1.8} />
          </span>
          <span className="pi-activity-row-tool" data-error={isError || undefined}>{name}</span>
          {stages != null && <span className="pi-activity-row-stages">{stages}</span>}
          {!onPreviewClick && <span className="pi-activity-row-preview">{preview}</span>}
        </button>
        {onPreviewClick && (
          <button type="button" className="pi-activity-row-preview pi-activity-file-link" onClick={clickPreview}>
            {preview}
          </button>
        )}
        {trailing}
        <ChevronDown size={12} strokeWidth={1.8} aria-hidden className="pi-activity-row-chevron" data-expanded={isOpen || undefined} />
      </div>
      <Collapse open={isOpen} id={detailsId} className="pi-tool-call-details" data-error={isError || undefined}>
        {children}
      </Collapse>
    </div>
  )
}
