// The page of one entry that is edited in place, beside its list: a memory topic, a scheduled task.
// - From top to bottom: the title with the page's actions, one line per property, the content
// - Looks like a document, not like a form: fields have no boxes, only what is typed and picked shows
// - Holds no data: the caller gives the fields and saves them
"use client"

import type { ReactNode } from "react"
import { LIBRARY_CLASS } from "@/components/ui/Library"
import { cn } from "@/lib/utils"

/** A text field of the page, without a box. */
export const EDITOR_INPUT_CLASS = "h-7 w-full min-w-0 bg-transparent text-xs text-ink outline-none placeholder:text-ink-faint dark:[color-scheme:dark]"
export const EDITOR_TITLE_CLASS = "w-full min-w-0 bg-transparent text-lg font-semibold leading-7 text-ink outline-none placeholder:text-ink-faint"

export function EditorPage({ actions, title, properties, children, notice }: {
  actions?: ReactNode
  /** The title's text or field; absent while the entry loads. */
  title?: ReactNode
  /** `EditorProperty` lines. */
  properties?: ReactNode
  children: ReactNode
  /** Stays in sight at the bottom, e.g. why a change was refused. */
  notice?: ReactNode
}) {
  return (
    <div className={cn(LIBRARY_CLASS, "flex-col")}>
      <div className="flex min-h-0 flex-1 flex-col overflow-y-auto">
        <div className="mx-auto flex w-full max-w-3xl flex-1 flex-col px-4 pb-6 pt-3 @2xl:px-6">
          {title && <div className="flex min-w-0 items-center gap-2"><div className={EDITOR_TITLE_CLASS}>{title}</div>{actions}</div>}
          {properties && <div className="mt-1 flex flex-col">{properties}</div>}
          {children}
        </div>
      </div>
      {notice}
    </div>
  )
}

/** One property on a line: its name and the control that changes it. */
export function EditorProperty({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex min-h-7 min-w-0 items-center gap-3">
      <span className="w-20 shrink-0 text-xs text-ink-faint">{label}</span>
      <div className="flex min-w-0 flex-1 items-center">{children}</div>
    </div>
  )
}

/** A part of the content under a quiet name. */
export function EditorSection({ name, actions, children }: { name: string; actions?: ReactNode; children: ReactNode }) {
  return (
    <section aria-label={name} className="mt-5 shrink-0">
      <div className="flex h-7 items-center justify-between text-[11px] text-ink-subtle"><h3>{name}</h3>{actions}</div>
      {children}
    </section>
  )
}
