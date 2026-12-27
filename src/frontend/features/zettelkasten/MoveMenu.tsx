// Puts a note into another folder, from its card and from its page.
"use client"

import { Check, FolderInput } from "lucide-react"
import { MenuPopover } from "@/components/ui/MenuPopover"
import type { ZettelkastenEntry } from "@/lib/client"
import type { ZettelkastenLibrary } from "./useZettelkasten"

export const folderLabel = (name: string) => name || "Unsorted"

export function MoveMenu({ entry, library }: { entry: ZettelkastenEntry; library: ZettelkastenLibrary }) {
  return (
    <MenuPopover trigger={(open, toggle) => (
      <button type="button" aria-label={`Move ${entry.title}`} aria-haspopup="menu" aria-expanded={open} onClick={toggle}
        className="flex h-6 w-6 items-center justify-center rounded-md text-ink-subtle transition-colors hover:bg-hover hover:text-ink">
        <FolderInput aria-hidden className="h-3.5 w-3.5" />
      </button>
    )}>
      {(open, close) => open && (
        <div role="menu" aria-label="Folder" className="motion-popover absolute right-0 top-full z-20 mt-1 max-h-64 min-w-40 overflow-y-auto rounded-lg border border-divider/50 bg-surface p-1 shadow-[var(--shadow-lg)]">
          {["", ...library.folders].map((folder) => (
            <button key={folder} type="button" role="menuitemradio" aria-checked={folder === entry.folder}
              onClick={() => {
                close()
                if (folder !== entry.folder) void library.moveNote(entry.name, folder)
              }}
              className="flex h-7 w-full items-center gap-2 rounded-md px-2 text-left text-xs text-ink-muted hover:bg-hover hover:text-ink">
              <span className="min-w-0 flex-1 truncate">{folderLabel(folder)}</span>
              {folder === entry.folder && <Check aria-hidden className="h-3 w-3 shrink-0" />}
            </button>
          ))}
        </div>
      )}
    </MenuPopover>
  )
}
