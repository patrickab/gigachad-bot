// Puts a note into another folder, from its card and from its page.
"use client"

import { FolderInput } from "lucide-react"
import { ActionMenu, ActionMenuItem } from "@/components/ui/ActionMenu"
import type { ZettelkastenEntry } from "@/lib/client"
import type { ZettelkastenLibrary } from "./useZettelkasten"

export const folderLabel = (name: string) => name || "Unsorted"

export function MoveMenu({ entry, library }: { entry: ZettelkastenEntry; library: ZettelkastenLibrary }) {
  return (
    <ActionMenu label="Folder" align="right" className="max-h-64 min-w-40 overflow-y-auto border border-divider/50 bg-surface shadow-[var(--shadow-lg)]" trigger={(open, toggle) => (
      <button type="button" aria-label={`Move ${entry.title}`} aria-haspopup="menu" aria-expanded={open} onClick={toggle}
        className="flex h-6 w-6 items-center justify-center rounded-md text-ink-subtle transition-colors hover:bg-hover hover:text-ink">
        <FolderInput aria-hidden className="h-3.5 w-3.5" />
      </button>
    )}>
      {(close) => ["", ...library.folders].map((folder) => (
        <ActionMenuItem key={folder} checked={folder === entry.folder}
          onClick={() => {
            close()
            if (folder !== entry.folder) void library.moveNote(entry.name, folder)
          }}>
          <span className="min-w-0 flex-1 truncate">{folderLabel(folder)}</span>
        </ActionMenuItem>
      ))}
    </ActionMenu>
  )
}
