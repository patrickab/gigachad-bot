// The zettelkasten as a view that floats and snaps: one view for all notes, whose `path` is the open note's name, "" for the list.
"use client"

import dynamic from "next/dynamic"
import { LibraryBig } from "lucide-react"
import { defineSnapView, openSnapView } from "@/components/ui/snap-view/defineSnapView"
import { navigateView, openViews } from "@/components/ui/snap-view/openViews"

const LazyZettelkasten = dynamic(() => import("./Zettelkasten").then((m) => ({ default: m.Zettelkasten })), { ssr: false })

/** Wide enough for the folders beside a text column with diagrams. */
const FIRST_SIZE = { width: 1080, height: 780 }
const EDGE_GAP_PX = 32
const TOP_PX = 80

export const zettelkastenView = defineSnapView({
  kind: "zettelkasten",
  noun: "zettelkasten",
  icon: LibraryBig,
  useTitle: () => "Zettelkasten",
  render: ({ id, path }) => <LazyZettelkasten note={path || null} onOpen={(name) => navigateView(id, { path: name ?? "" })} />,
  showsFile: false,
})

function firstRect() {
  const width = Math.min(FIRST_SIZE.width, window.innerWidth - 2 * EDGE_GAP_PX)
  const height = Math.min(FIRST_SIZE.height, window.innerHeight - TOP_PX - EDGE_GAP_PX)
  return { x: window.innerWidth - width - EDGE_GAP_PX, y: TOP_PX, width, height }
}

/** Show the zettelkasten on top, at `note` or where it was left. */
export function openZettelkasten(note?: string) {
  const open = openViews.get().find((view) => view.kind === zettelkastenView.kind)
  const path = note ?? open?.path ?? ""
  if (open) navigateView(open.id, { path })
  openSnapView(zettelkastenView, { path, projectSlug: null }, open ? undefined : firstRect())
}
