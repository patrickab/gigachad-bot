// The link below a file change in a Pi transcript whose file is a zettelkasten note: a new note is shown by its card (./ThreadWidgets), a revised one by this.
// - Agents name notes as `zettelkasten_search` answers them, `$ZK_ROOT/<folder>/<note>.md`, or by their path in the default folder
"use client"

import { LibraryBig } from "lucide-react"
import { openZettelkastenNote } from "@/features/zettelkasten/snapZettelkastenView"
import { registerToolRenderer } from "./renderers"

const NOTE_PATH = /^(?:\$ZK_ROOT|\$\{ZK_ROOT\}|~\/zettelkasten|\/(?:home|Users)\/[^/]+\/zettelkasten)\/(?:[^./][^/]*\/)?([^./][^/]*)\.md$/

/** The name of the note at `path`, null for any other file. */
export function noteNameAt(path: unknown): string | null {
  return typeof path === "string" ? NOTE_PATH.exec(path)?.[1] ?? null : null
}

for (const tool of ["edit", "write"]) {
  registerToolRenderer(tool, (call, run, next) => {
    const name = noteNameAt(call.arguments.path)
    if (name === null || !run || run.running || run.isError) return next()
    return <>
      {next()}
      <button type="button" onClick={() => openZettelkastenNote(name)} className="flex min-w-0 items-center gap-1.5 rounded px-1 py-0.5 text-left text-xs text-ink-muted hover:text-ink">
        <LibraryBig aria-hidden className="h-3 w-3 shrink-0" /><span className="truncate">Open note {name}</span>
      </button>
    </>
  })
}
