// The user's zettelkasten as an overview: every folder with its notes as cards and a search, or a graph of the notes' links.
// A card opens its note beside it (`Note.tsx`).
"use client"

import { useState, type ReactNode } from "react"
import { FolderPlus, LayoutGrid, Pencil, Trash2, Waypoints } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { InlineText } from "@/components/ui/InlineText"
import { LIBRARY_CLASS, LIBRARY_ICON_CLASS, LibraryCard, LibraryCards, LibraryNote, LibraryScroll, LibrarySearch, LibrarySection } from "@/components/ui/Library"
import { StatusDot } from "@/components/ui/StatusDot"
import { useDebouncedValue } from "@/hooks/useDebouncedValue"
import { cn } from "@/lib/utils"
import { folderLabel, MoveMenu } from "./MoveMenu"
import { NoteGraph } from "./NoteGraph"
import { byFolder, useZettelkasten, type NoteFolder, type ZettelkastenLibrary } from "./useZettelkasten"

const SEARCH_DELAY_MS = 200

const linksLabel = (links: number) => links === 1 ? "1 link" : `${links} links`

/** The folders with the notes that match `query`; `onOpen` shows a note, `shownNote` is the one on screen. */
export function Zettelkasten({ isShown, query, onQuery, shownNote, onOpen }: {
  isShown: boolean
  query: string
  onQuery: (query: string) => void
  shownNote: string | null
  onOpen: (name: string, title?: string) => void
}) {
  const [isAddingFolder, setIsAddingFolder] = useState(false)
  const [isGraph, setIsGraph] = useState(false)
  const searched = useDebouncedValue(query.trim(), SEARCH_DELAY_MS)
  const library = useZettelkasten(searched, isShown)
  const shownFolders = byFolder(library.found ?? [], searched ? [] : library.folders)
  return (
    <section aria-label="Notes" className={cn(LIBRARY_CLASS, "flex-col")}>
      <LibrarySearch label="Search notes" query={query} onQuery={onQuery} actions={<>
        {!isGraph && <IconButton icon={FolderPlus} label="New folder" onClick={() => setIsAddingFolder(true)} />}
        <IconButton icon={isGraph ? LayoutGrid : Waypoints} label={isGraph ? "Show folders" : "Show graph"} onClick={() => setIsGraph(!isGraph)} />
      </>} />
      {isGraph && library.found && library.found.length > 0
        ? <><NoteGraph notes={library.found} onOpen={onOpen} /><ErrorText className="px-4 py-2">{library.error}</ErrorText></>
        : <LibraryScroll>
          <ErrorText className="px-2 py-2">{library.error}</ErrorText>
          {isAddingFolder && !isGraph && <InlineText value="" label="Folder name" startEditing onSave={library.createFolder} onDone={() => setIsAddingFolder(false)} className="mb-2" />}
          {library.found && (isGraph ? library.found : shownFolders).length === 0 && <LibraryNote>{searched ? "No matches" : "No notes yet"}</LibraryNote>}
          {library.found && !isGraph && shownFolders.map((folder) => (
            <FolderSection key={folder.name} folder={folder} library={library}>
              <LibraryCards>{folder.notes.map((entry) => (
                <li key={entry.name} className="min-w-0">
                  <LibraryCard title={entry.title} summary={entry.summary} control={entry.isUnread && <StatusDot tone="attention" label="Unread" className="mt-1.5" />} isShown={entry.name === shownNote}
                    footer={entry.tags.length > 0 && <span className="min-w-0 truncate">{entry.tags.join(" · ")}</span>}
                    footerEnd={entry.links.length > 0 && linksLabel(entry.links.length)}
                    onOpen={() => onOpen(entry.name, entry.title)} actions={<MoveMenu entry={entry} library={library} />} />
                </li>
              ))}</LibraryCards>
            </FolderSection>
          ))}
        </LibraryScroll>}
    </section>
  )
}

/** A folder's name and count over its notes; unsorted notes have no folder to rename or delete. */
function FolderSection({ folder: { name, notes }, library, children }: { folder: NoteFolder; library: ZettelkastenLibrary; children: ReactNode }) {
  const [isRenaming, setIsRenaming] = useState(false)
  if (isRenaming) {
    return (
      <section aria-label={name}>
        <InlineText value={name} label="Folder name" startEditing onSave={(to) => library.renameFolder(name, to)} onDone={() => setIsRenaming(false)} />
        {children}
      </section>
    )
  }
  return (
    <LibrarySection name={folderLabel(name)} count={notes.length} actions={name && (
      <>
        <IconButton icon={Pencil} label={`Rename ${name}`} className={LIBRARY_ICON_CLASS} onClick={() => setIsRenaming(true)} />
        {notes.length === 0 && <IconButton icon={Trash2} label={`Delete ${name}`} className={LIBRARY_ICON_CLASS} onClick={() => void library.deleteFolder(name)} />}
      </>
    )}>
      {children}
    </LibrarySection>
  )
}
