// One note of the zettelkasten to read or edit (`NoteEditor`), the content beside the overview.
// - It names its tags and the notes that link to it; opening it marks it as read
"use client"

import { useState, type MouseEvent } from "react"
import { Pencil, Trash2 } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { LIBRARY_CLASS, LIBRARY_ICON_CLASS, LibraryPageHead } from "@/components/ui/Library"
import { markZettelkastenNoteRead, zettelkastenNote, type ZettelkastenEntry, type ZettelkastenNote } from "@/lib/client"
import { cn } from "@/lib/utils"
import { folderLabel, MoveMenu } from "./MoveMenu"
import { linkedNote, linkingTo, withNoteImages, withNoteLinks } from "./noteLinks"
import { hasDraft, NoteEditor } from "./NoteEditor"
import { useRefreshed, useZettelkasten } from "./useZettelkasten"

/** The note, marked as read once it is there: read again each time, so a revision that arrives meanwhile counts as read too. */
async function openedNote(name: string, signal: AbortSignal): Promise<ZettelkastenNote> {
  const note = await zettelkastenNote(name, signal)
  // Failing to note it only leaves the note marked as unread.
  if (note.isUnread && !signal.aborted) void markZettelkastenNoteRead(name).catch(() => {})
  return note
}

/** The note `name` to read or edit. `onOpen` follows a link to another one, `onOpenTag` shows a tag's notes, `onDeleted` hears that it is gone. */
export function Note({ name, isShown, onOpen, onOpenTag, onDeleted }: { name: string; isShown: boolean; onOpen: (name: string) => void; onOpenTag: (tag: string) => void; onDeleted: () => void }) {
  const library = useZettelkasten("", isShown)
  const { value: note, error } = useRefreshed(name, (signal) => openedNote(name, signal), isShown, library.version)
  const [isEditing, setIsEditing] = useState(() => hasDraft(name))
  // The list follows a move at once, the note only with its next read
  const entry = library.notes?.find((listed) => listed.name === name) ?? note

  const linking = linkingTo(name, library.notes ?? [])

  const remove = (target: ZettelkastenEntry) => {
    library.deleteNote(target)
    onDeleted()
  }
  const followLink = (event: MouseEvent) => {
    const target = linkedNote((event.target as Element).closest("a")?.getAttribute("href"))
    if (target === null) return
    event.preventDefault()
    onOpen(target)
  }

  return (
    <section aria-label="Note" className={cn(LIBRARY_CLASS, "min-w-0 flex-col")}>
      <LibraryPageHead place={entry && folderLabel(entry.folder)} actions={entry && <>
        {!isEditing && <IconButton icon={Pencil} label="Edit note" className={LIBRARY_ICON_CLASS} onClick={() => setIsEditing(true)} />}
        <MoveMenu entry={entry} library={library} />
        <IconButton icon={Trash2} label="Delete note" className={LIBRARY_ICON_CLASS} onClick={() => remove(entry)} />
      </>} />
      {isEditing ? <NoteEditor name={name} library={library} onDone={() => setIsEditing(false)} /> : <div className="min-h-0 flex-1 overflow-y-auto border-t border-divider/50 px-4 pb-10 pt-3 @2xl:px-6">
        <ErrorText className="py-2">{error}</ErrorText>
        {note && (
          <article aria-label={note.title} className="mx-auto max-w-3xl" onClick={followLink}>
            <h1 className="text-lg font-semibold @2xl:text-xl">{note.title}</h1>
            {note.summary && <p className="mt-1 text-sm text-ink-muted">{note.summary}</p>}
            {(note.tags.length > 0 || note.created) && <dl aria-label="Properties" className="mt-4 grid grid-cols-[auto_1fr] gap-x-6 gap-y-1 border-y border-divider/50 py-2.5 text-xs">
              {note.tags.length > 0 && (
                <>
                  <dt className="text-ink-faint">tags</dt>
                  <dd className="flex flex-wrap gap-x-3 gap-y-1 text-ink-muted">
                    {note.tags.map((tag) => <button key={tag} type="button" onClick={() => onOpenTag(tag)} className="rounded hover:text-ink">#{tag}</button>)}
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
                      <button type="button" onClick={() => onOpen(entry.name)} className="w-full rounded-md px-3 py-1.5 text-left hover:bg-hover">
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
