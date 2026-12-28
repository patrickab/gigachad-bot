// Pi's `/files` in a thread: a file picked there opens in the tab's file panel, once, when the pick arrives live. In the transcript it
// is a row that opens the file again. Importing this module registers the row.
"use client"

import { createContext, useContext, useEffect, useLayoutEffect, useRef } from "react"
import { FileText } from "lucide-react"
import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { liveThread, type ThreadItem } from "@/lib/client"
import { registerItemRenderer } from "@/features/threads/renderers"
import { isRecord } from "@/lib/utils"

const OPEN_FILE_ITEM = { harness: "pi", type: "custom/open-file" }

/** Where a row's file opens and the folder its name is shown relative to. */
export const OpenFileContext = createContext<FileLinks | null>(null)

interface OpenFileRequest {
  itemId: string
  path: string
}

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

/** Opens each file picked in `threadId` while mounted, once; picks already in the loaded transcript never. */
export function useLiveOpenFileRequests(threadId: string, openFile: (path: string) => void): void {
  const openFileRef = useRef(openFile)
  useLayoutEffect(() => { openFileRef.current = openFile }, [openFile])
  useEffect(() => {
    const { store } = liveThread(threadId)
    /** Item ids of requests loaded or opened; null while the thread is not loaded. */
    let handled: Set<string> | null = null
    let earlier = store.get().thread.earlier
    const openArrivedRequests = () => {
      const { isLoaded, thread } = store.get()
      if (!isLoaded) {
        handled = null
        return
      }
      const requests = openFileRequests(thread.transcript.items)
      // Requests on a page of older items are old ones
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
        className="flex items-center gap-1.5 rounded px-1 py-0.5 text-left hover:text-ink disabled:hover:text-ink-muted"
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
