// The user's zettelkasten: every folder with its notes and a search, or one note to read or edit (`NoteEditor`) beside them.
// - With room for both, an open note has the folders beside it; in a narrow window it takes their place
// - The notes show by folder or as a graph of their links; a note names its tags and the notes that link to it
// - Opening a note marks it as read
"use client"

import { useState, type MouseEvent, type ReactNode } from "react"
import { ArrowLeft, Check, FolderInput, FolderPlus, LayoutGrid, Pencil, Trash2, Waypoints } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Disclosure } from "@/components/ui/Disclosure"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { InlineText } from "@/components/ui/InlineText"
import { MenuPopover } from "@/components/ui/MenuPopover"
import { useDebouncedValue } from "@/hooks/useDebouncedValue"
import { markZettelkastenNoteRead, zettelkastenNote, type ZettelkastenEntry, type ZettelkastenNote } from "@/lib/client"
import { cn } from "@/lib/utils"
import { linkedNote, linkingTo, withNoteImages, withNoteLinks } from "./noteLinks"
import { hasDraft, NoteEditor } from "./NoteEditor"
import { NoteGraph } from "./NoteGraph"
import { byFolder, useRefreshed, useZettelkasten, type NoteFolder, type ZettelkastenLibrary } from "./useZettelkasten"

const SEARCH_DELAY_MS = 200
const FOCUS_CLASS = "focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
const SMALL_ICON_CLASS = "h-6 w-6"

const folderLabel = (name: string) => name || "Unsorted"

/** The note `note` beside the folders, or the folders alone for null; `onOpen` goes to another note or back to them. */
export function Zettelkasten({ note, onOpen }: { note: string | null; onOpen: (name: string | null) => void }) {
  const [query, setQuery] = useState("")
  const [isAddingFolder, setIsAddingFolder] = useState(false)
  const [prefersGraph, setPrefersGraph] = useState(false)
  const searched = useDebouncedValue(query.trim(), SEARCH_DELAY_MS)
  const library = useZettelkasten(searched)
  const isReading = note !== null
  const isGraph = prefersGraph && !isReading
  const shownFolders = byFolder(library.found ?? [], searched ? [] : library.folders)
  return (
    <div className="@container flex min-h-0 flex-1 text-ink">
      <section aria-label="Notes" className={cn("min-h-0 min-w-0 flex-col", isReading ? "hidden w-64 shrink-0 border-r border-divider/50 @3xl:flex" : "flex flex-1")}>
        <div className={cn("flex shrink-0 items-center gap-1 pb-2 pt-3", isReading ? "px-2" : "px-4")}>
          <input type="search" aria-label="Search notes" placeholder="Search" value={query} onChange={(event) => setQuery(event.target.value)}
            className="min-w-0 flex-1 rounded-md bg-surface-elevated px-3 py-1.5 text-sm text-ink outline-none placeholder:text-ink-faint focus:bg-hover [&::-webkit-search-cancel-button]:grayscale" />
          {!isGraph && <IconButton icon={FolderPlus} label="New folder" onClick={() => setIsAddingFolder(true)} />}
          {!isReading && <IconButton icon={isGraph ? LayoutGrid : Waypoints} label={isGraph ? "Show folders" : "Show graph"} onClick={() => setPrefersGraph(!isGraph)} />}
        </div>
        {isGraph && library.found && library.found.length > 0 && <NoteGraph notes={library.found} onOpen={onOpen} />}
        <div className={cn("min-h-0 overflow-y-auto", isGraph ? "shrink-0" : "flex-1 pb-6", isReading ? "px-2" : "px-4")}>
          <ErrorText className="py-2">{library.error}</ErrorText>
          {isAddingFolder && !isGraph && <InlineText value="" label="Folder name" startEditing onSave={library.createFolder} onDone={() => setIsAddingFolder(false)} className="mb-2" />}
          {library.found && (isGraph ? library.found : shownFolders).length === 0 && <p className="py-2 text-sm text-ink-faint">{searched ? "No matches" : "No notes yet"}</p>}
          {library.found && !isGraph && shownFolders.map((folder) => (
            <FolderSection key={folder.name} folder={folder} library={library}>
              <ul className={isReading ? "pb-2" : "grid gap-2 pb-4 pt-1 @2xl:grid-cols-2 @5xl:grid-cols-3"}>
                {folder.notes.map((entry) => (
                  <li key={entry.name} className="min-w-0">
                    {isReading
                      ? <NoteRow entry={entry} isOpen={entry.name === note} onOpen={() => onOpen(entry.name)} />
                      : <NoteCard entry={entry} library={library} onOpen={() => onOpen(entry.name)} />}
                  </li>
                ))}
              </ul>
            </FolderSection>
          ))}
        </div>
      </section>
      {isReading && <NoteReader key={note} name={note} library={library} onOpen={onOpen} onOpenTag={(tag) => {
        // The search takes regular expressions: this one leaves out longer tags.
        setQuery(`#${tag}(\\s|$)`)
        setPrefersGraph(false)
        onOpen(null)
      }} />}
    </div>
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
    <section aria-label={folderLabel(name)}>
      <Disclosure
        defaultOpen
        summary={<><span className="truncate font-medium">{folderLabel(name)}</span><span className="text-ink-faint">{notes.length}</span></>}
        actions={name && (
          <>
            <IconButton icon={Pencil} label={`Rename ${name}`} className={SMALL_ICON_CLASS} onClick={() => setIsRenaming(true)} />
            {notes.length === 0 && <IconButton icon={Trash2} label={`Delete ${name}`} className={SMALL_ICON_CLASS} onClick={() => void library.deleteFolder(name)} />}
          </>
        )}
      >
        {children}
      </Disclosure>
    </section>
  )
}

function UnreadDot() {
  return <span role="img" aria-label="Unread" className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-ink" />
}

function NoteCard({ entry, library, onOpen }: { entry: ZettelkastenEntry; library: ZettelkastenLibrary; onOpen: () => void }) {
  return (
    <div className="group relative h-full rounded-lg bg-surface-elevated hover:bg-hover">
      <button type="button" onClick={onOpen} className={`flex h-full w-full min-w-0 items-start gap-2 rounded-lg py-2.5 pl-3 pr-9 text-left ${FOCUS_CLASS}`}>
        <span className="min-w-0 flex-1">
          <span className="line-clamp-2 text-sm font-medium">{entry.title}</span>
          <span className="mt-0.5 line-clamp-3 text-xs text-ink-muted">{entry.summary}</span>
        </span>
        {entry.isUnread && <UnreadDot />}
      </button>
      <div className="absolute right-1 top-1 opacity-0 transition-opacity focus-within:opacity-100 group-hover:opacity-100 has-[[aria-expanded=true]]:opacity-100 [@media(hover:none)]:opacity-100">
        <MoveMenu entry={entry} library={library} />
      </div>
    </div>
  )
}

function NoteRow({ entry, isOpen, onOpen }: { entry: ZettelkastenEntry; isOpen: boolean; onOpen: () => void }) {
  return (
    <button type="button" aria-current={isOpen || undefined} onClick={onOpen}
      className={cn("flex w-full min-w-0 items-start gap-2 rounded-md py-1 pl-5 pr-2 text-left text-xs hover:bg-hover", isOpen ? "bg-hover text-ink" : "text-ink-muted", FOCUS_CLASS)}>
      <span className="min-w-0 flex-1 truncate">{entry.title}</span>
      {entry.isUnread && <UnreadDot />}
    </button>
  )
}

/** Puts a note into another folder. */
function MoveMenu({ entry, library }: { entry: ZettelkastenEntry; library: ZettelkastenLibrary }) {
  return (
    <MenuPopover trigger={(open, toggle) => (
      <button type="button" aria-label={`Move ${entry.title}`} aria-haspopup="menu" aria-expanded={open} onClick={toggle}
        className={`flex h-6 w-6 items-center justify-center rounded-md text-ink-subtle transition-colors hover:bg-hover hover:text-ink ${FOCUS_CLASS}`}>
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
              className={`flex h-7 w-full items-center gap-2 rounded-md px-2 text-left text-xs text-ink-muted hover:bg-hover hover:text-ink ${FOCUS_CLASS}`}>
              <span className="min-w-0 flex-1 truncate">{folderLabel(folder)}</span>
              {folder === entry.folder && <Check aria-hidden className="h-3 w-3 shrink-0" />}
            </button>
          ))}
        </div>
      )}
    </MenuPopover>
  )
}

/** The note, marked as read once it is there: read again each time, so a revision that arrives meanwhile counts as read too. */
async function openedNote(name: string, signal: AbortSignal): Promise<ZettelkastenNote> {
  const note = await zettelkastenNote(name, signal)
  // Failing to note it only leaves the note marked as unread.
  if (note.isUnread && !signal.aborted) void markZettelkastenNoteRead(name).catch(() => {})
  return note
}

function NoteReader({ name, library, onOpen, onOpenTag }: { name: string; library: ZettelkastenLibrary; onOpen: (name: string | null) => void; onOpenTag: (tag: string) => void }) {
  const { value: note, error } = useRefreshed(name, (signal) => openedNote(name, signal), library.version)
  const [isEditing, setIsEditing] = useState(() => hasDraft(name))
  // The list follows a move at once, the note only with its next read
  const entry = library.notes?.find((listed) => listed.name === name) ?? note

  const linking = linkingTo(name, library.notes ?? [])

  const remove = (target: ZettelkastenEntry) => {
    library.deleteNote(target)
    onOpen(null)
  }
  const followLink = (event: MouseEvent) => {
    const target = linkedNote((event.target as Element).closest("a")?.getAttribute("href"))
    if (target === null) return
    event.preventDefault()
    onOpen(target)
  }

  return (
    <section aria-label="Note" className="flex min-h-0 min-w-0 flex-1 flex-col">
      <div className="flex shrink-0 items-center gap-1 px-2 pt-2">
        <IconButton icon={ArrowLeft} label="All notes" onClick={() => onOpen(null)} />
        <span className="min-w-0 flex-1 truncate text-xs text-ink-faint">{entry && folderLabel(entry.folder)}</span>
        {entry && !isEditing && <IconButton icon={Pencil} label="Edit note" className={SMALL_ICON_CLASS} onClick={() => setIsEditing(true)} />}
        {entry && <MoveMenu entry={entry} library={library} />}
        {entry && <IconButton icon={Trash2} label="Delete note" className={SMALL_ICON_CLASS} onClick={() => remove(entry)} />}
      </div>
      {isEditing ? <NoteEditor name={name} library={library} onDone={() => setIsEditing(false)} /> : <div className="min-h-0 flex-1 overflow-y-auto px-6 pb-10">
        <ErrorText className="py-2">{error}</ErrorText>
        {note && (
          <article aria-label={note.title} className="mx-auto max-w-3xl" onClick={followLink}>
            <h1 className="text-xl font-semibold">{note.title}</h1>
            {note.summary && <p className="mt-1 text-sm text-ink-muted">{note.summary}</p>}
            {(note.tags.length > 0 || note.created) && <dl aria-label="Properties" className="mt-4 grid grid-cols-[auto_1fr] gap-x-6 gap-y-1 border-y border-divider/50 py-2.5 text-xs">
              {note.tags.length > 0 && (
                <>
                  <dt className="text-ink-faint">tags</dt>
                  <dd className="flex flex-wrap gap-x-3 gap-y-1 text-ink-muted">
                    {note.tags.map((tag) => <button key={tag} type="button" onClick={() => onOpenTag(tag)} className={`rounded hover:text-ink ${FOCUS_CLASS}`}>#{tag}</button>)}
                  </dd>
                </>
              )}
              {note.created && <><dt className="text-ink-faint">created</dt><dd className="text-ink-muted"><time dateTime={note.created}>{note.created}</time></dd></>}
            </dl>}
            <div className="mt-6">
              <LaTeXMarkdown content={withNoteLinks(withNoteImages(note.body), (target) => library.notes?.find((listed) => listed.name === target)?.title)} />
            </div>
            {linking.length > 0 && (
              <section aria-label="Linked from" className="mt-10">
                <h2 className="mb-1 text-xs text-ink-faint">Linked from</h2>
                <ul className="-mx-3">
                  {linking.map((entry) => (
                    <li key={entry.name}>
                      <button type="button" onClick={() => onOpen(entry.name)} className={`w-full rounded-md px-3 py-1.5 text-left hover:bg-hover ${FOCUS_CLASS}`}>
                        <span className="block truncate text-sm">{entry.title}</span>
                        <span className="block truncate text-xs text-ink-muted">{entry.summary}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              </section>
            )}
          </article>
        )}
      </div>}
    </section>
  )
}
