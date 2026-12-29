// The zettelkasten as an overview in the left sidebar, and each note as content beside the tab.
"use client"

import dynamic from "next/dynamic"
import { LibraryBig, NotebookText } from "lucide-react"
import { showContent, useIsContentShown, useShownContent } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { closeView, navigateView } from "@/components/ui/snap-view/openViews"
import { openSidebarTool, useIsToolShown } from "@/components/ui/snap-view/sidebarTools"

const LazyZettelkasten = dynamic(() => import("./Zettelkasten").then((m) => ({ default: m.Zettelkasten })), { ssr: false })
const LazyNote = dynamic(() => import("./Note").then((m) => ({ default: m.Note })), { ssr: false })

function OpenNote({ id, path }: { id: string; path: string }) {
  return (
    // The search takes regular expressions: this one leaves out longer tags
    <LazyNote key={path} name={path} isShown={useIsContentShown(id)} onOpen={(name) => navigateView(id, { path: name, title: undefined })} onDeleted={() => closeView(id)}
      onOpenTag={(tag) => openSidebarTool(zettelkastenView, `#${tag}(\\s|$)`)} />
  )
}

/** `path` is the note's name. */
export const noteView = defineSnapView({
  kind: "zettelkasten-note",
  noun: "note",
  icon: NotebookText,
  useTitle: ({ title, path }) => title ?? path,
  render: ({ id, path }) => <OpenNote id={id} path={path} />,
  showsFile: false,
})

export function openZettelkastenNote(name: string, title?: string) {
  showContent(noteView, { path: name, title })
}

function NotesOverview({ id, query, onQuery }: { id: string; query: string; onQuery: (query: string) => void }) {
  return <LazyZettelkasten isShown={useIsToolShown(id)} query={query} onQuery={onQuery} shownNote={useShownContent(noteView)} onOpen={openZettelkastenNote} />
}

/** `path` is the search. */
export const zettelkastenView = defineSnapView({
  kind: "zettelkasten",
  noun: "zettelkasten",
  icon: LibraryBig,
  useTitle: () => "Zettelkasten",
  render: ({ id, path }) => <NotesOverview id={id} query={path} onQuery={(query) => navigateView(id, { path: query })} />,
  showsFile: false,
  sidebarTool: { order: 2, scope: "app", altKey: "z", windowSize: { width: 900, height: 680 } },
})
