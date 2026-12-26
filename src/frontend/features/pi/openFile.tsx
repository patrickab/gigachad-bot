// Pi's `/files` in a thread (`pi-extensions/files.ts`): its `open-file` custom message, a `custom/open-file` harness item with
// `details.path` (absolute), opens that file in the tab's file panel, as the old Pi tab did on its `Open file:` notice.
// - Opens once, when the item arrives live: the items present when the thread is (re)loaded are never opened, an item
//   already opened never again. Tracked per mounted view (`ThreadView` calls `useLiveOpenFileRequests`)
// - In the transcript the item is a small row naming the file; a click opens it again through the transcript's
//   `OpenFileContext` (`ThreadTranscript` provides its file links). Importing this module registers the row
"use client"

import { createContext, useContext, useEffect, useLayoutEffect, useRef } from "react"
import { FileText } from "lucide-react"
import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { liveThread, type ThreadItem } from "@/lib/client"
import { registerItemRenderer } from "@/features/threads/renderers"
import { isRecord } from "@/lib/utils"

const OPEN_FILE_ITEM = { harness: "pi", type: "custom/open-file" }

/** The transcript's file links: where the row's file opens and the folder its name is shown relative to. */
export const OpenFileContext = createContext<FileLinks | null>(null)

interface OpenFileRequest {
  itemId: string
  path: string
}

/** The absolute path a Pi `custom/open-file` item asks to open, undefined for every other item. */
function requestedPath(item: ThreadItem): string | undefined {
  const isOpenFileItem = item.kind === "harness" && item.harness === OPEN_FILE_ITEM.harness && item.type === OPEN_FILE_ITEM.type
  if (!isOpenFileItem || !isRecord(item.payload) || !isRecord(item.payload.details)) return undefined
  const { path } = item.payload.details
  return typeof path === "string" && path ? path : undefined
}

function openFileRequests(items: readonly ThreadItem[]): OpenFileRequest[] {
  return items.flatMap((item) => {
    const path = requestedPath(item)
    return path === undefined ? [] : [{ itemId: item.itemId, path }]
  })
}

/** Open each `open-file` item of `threadId` that arrives while mounted in `openFile`, once; loaded ones never. */
export function useLiveOpenFileRequests(threadId: string, openFile: (path: string) => void): void {
  const openFileRef = useRef(openFile)
  useLayoutEffect(() => { openFileRef.current = openFile }, [openFile])
  useEffect(() => {
    const { store } = liveThread(threadId)
    /** The requests already loaded or opened; null while the thread is not loaded, so the next load sets them anew. */
    let handled: Set<string> | null = null
    let earlier = store.get().thread.earlier
    const openArrivedRequests = () => {
      const { isLoaded, thread } = store.get()
      if (!isLoaded) {
        handled = null
        return
      }
      const requests = openFileRequests(thread.transcript.items)
      // An older page was loaded: its requests are old ones
      const isPageLoaded = thread.earlier !== earlier
      earlier = thread.earlier
      if (handled === null || isPageLoaded) {
        handled = new Set(requests.map((request) => request.itemId))
        return
      }
      for (const request of requests) {
        if (handled.has(request.itemId)) continue
        handled.add(request.itemId)
        openFileRef.current(request.path)
      }
    }
    openArrivedRequests()
    return store.subscribe(openArrivedRequests)
  }, [threadId])
}

/** `path` relative to `base` (`src/app.ts`) when inside it, else unchanged. */
function shownPath(path: string, base: string | undefined): string {
  const folder = base?.replace(/\/+$/, "")
  return folder && path.startsWith(`${folder}/`) ? path.slice(folder.length + 1) : path
}

function OpenFileRow({ path }: { path: string }) {
  const fileLinks = useContext(OpenFileContext)
  const name = shownPath(path, fileLinks?.base)
  return (
    <div className="my-1 text-xs text-ink-muted">
      <button
        type="button"
        disabled={!fileLinks}
        onClick={() => fileLinks?.open(path)}
        title={path}
        className="flex items-center gap-1.5 rounded px-1 py-0.5 text-left hover:text-ink focus-visible:outline focus-visible:outline-1 disabled:hover:text-ink-muted"
      >
        <FileText size={12} aria-hidden="true" className="shrink-0" />
        Opened <span className="font-mono">{name}</span>
      </button>
    </div>
  )
}

registerItemRenderer(OPEN_FILE_ITEM, (item, next) => {
  const path = requestedPath(item)
  return path === undefined ? next() : <OpenFileRow path={path} />
})
