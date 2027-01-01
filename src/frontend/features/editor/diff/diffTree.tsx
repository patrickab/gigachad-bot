// The changed files of a diff as a tree with status, line and comment counts, and their totals. The list glides along
// with the current file until the user acts in it or filters it.
import { memo, useEffect, useEffectEvent, useMemo, useRef, useState, type RefObject } from "react"
import { animate, useMotionValue } from "framer-motion"
import { MessageSquare, Search, X } from "lucide-react"
import { FileTree, type FileTreeItem } from "@/components/ui/file-tree/FileTree"
import { useFileTree } from "@/components/ui/file-tree/useFileTree"
import { IconButton } from "@/components/ui/IconButton"
import type { DiffStatus, RootDiffFiles } from "@/lib/domain/files"
import { baseName } from "@/lib/paths"
import { cn, prefersReducedMotion } from "@/lib/utils"
import type { ReviewNote } from "./review"

type ChangedFile = RootDiffFiles["files"][number]
type LineCounts = { added: number; removed: number }

const STATUS_BADGE: Record<DiffStatus, string> = { modified: "M", added: "A", deleted: "D", renamed: "R", untracked: "U", conflict: "C" }

const STATUS_TONE: Partial<Record<DiffStatus, string>> = { added: "text-diff-added", untracked: "text-diff-added", deleted: "text-diff-removed", conflict: "text-diff-removed" }

const FILTER_MIN_FILES = 8

/** Share of the list's height kept between the current file and the list's edges. */
const LIST_MARGIN_SHARE = 0.25
// Critically damped: arrives without swinging back
const LIST_GLIDE = { type: "spring", stiffness: 400, damping: 40 } as const
const USER_EVENTS = ["wheel", "touchstart", "pointerdown", "keydown"] as const

function fileCounts(file: ChangedFile): LineCounts | null {
  return file.added === null || file.removed === null ? null : { added: file.added, removed: file.removed }
}

export function LineCountLabel({ counts }: { counts: LineCounts }) {
  return <>
    <span className="text-diff-added">+{counts.added}</span>
    <span className="text-diff-removed">−{counts.removed}</span>
  </>
}

function buildTree(files: ChangedFile[], select: (path: string) => void, notesByPath: Map<string, ReviewNote[]>): FileTreeItem<string>[] {
  const roots: FileTreeItem<string>[] = []
  for (const file of files) {
    const parts = file.path.split("/")
    let siblings = roots
    parts.slice(0, -1).forEach((name, depth) => {
      const id = `dir:${parts.slice(0, depth + 1).join("/")}`
      let folder = siblings.find((item) => item.id === id)
      if (!folder) {
        folder = { id, label: name, type: "folder", children: [] }
        siblings.push(folder)
      }
      siblings = folder.children!
    })
    const counts = fileCounts(file)
    const noteCount = notesByPath.get(file.path)?.length ?? 0
    siblings.push({
      id: file.path, label: parts[parts.length - 1], type: "element", badge: <span role="img" aria-label={file.status} className={cn("font-medium", STATUS_TONE[file.status])}>{STATUS_BADGE[file.status]}</span>,
      meta: (counts || noteCount > 0) && <>
        {noteCount > 0 && <span aria-label={`${noteCount} notes`} className="flex items-center gap-0.5 text-ink-muted"><MessageSquare className="h-2.5 w-2.5" />{noteCount}</span>}
        {counts && <LineCountLabel counts={counts} />}
      </>,
      onSelect: () => select(file.path),
    })
  }
  return compactFolders(roots)
}

/** Merges chains of single folders into one `a/b/c` row, which keeps the deepest id. */
function compactFolders(items: FileTreeItem<string>[]): FileTreeItem<string>[] {
  return items.map((item) => {
    let folder = item
    while (folder.children?.length === 1 && folder.children[0]!.type === "folder") {
      const child = folder.children[0]!
      folder = { ...child, label: `${folder.label}/${child.label}` }
    }
    return folder.children ? { ...folder, children: compactFolders(folder.children) } : folder
  })
}

/** Marks the row of `activePath`. Only that row and the folders above it are new objects, the tree skips the others. */
function withActiveRow(items: FileTreeItem<string>[], activePath: string | null): FileTreeItem<string>[] {
  const marked = items.map((item) => {
    if (item.id === activePath) return { ...item, isActive: true }
    const children = item.children && withActiveRow(item.children, activePath)
    return children === item.children ? item : { ...item, children }
  })
  return marked.some((item, index) => item !== items[index]) ? marked : items
}

function folderIds(files: ChangedFile[]): string[] {
  return files.flatMap((file) => file.path.split("/").slice(0, -1).map((_, depth, parts) => `dir:${parts.slice(0, depth + 1).join("/")}`))
}

/** The scroll position nearest to `from` that keeps `row` well inside the list, as far as the list can scroll. */
function listTopShowing(row: Element, list: HTMLElement, from: number): number {
  const { clientHeight, scrollHeight, scrollTop } = list
  const margin = clientHeight * LIST_MARGIN_SHARE
  const listEdge = list.getBoundingClientRect().top - scrollTop
  const { top, bottom } = row.getBoundingClientRect()
  const lowest = bottom - listEdge + margin - clientHeight
  const highest = top - listEdge - margin
  const nearest = Math.min(highest, Math.max(lowest, from))
  return Math.max(0, Math.min(scrollHeight - clientHeight, nearest))
}

/** Glides the list to the current file each time that changes, unless `isPaused`. The user's input in the list stops it. */
function useFollowedFile(scrollerRef: RefObject<HTMLElement | null>, activePath: string | null, isPaused: boolean) {
  // Keeps its speed when a glide gets a new destination: the browser's smooth scrolling starts each from a standstill
  const listTop = useMotionValue(0)
  const destination = useRef<number | null>(null)

  const follow = useEffectEvent(() => {
    const list = scrollerRef.current
    const row = list?.querySelector('[aria-current="page"]')
    if (!list || !row || isPaused) return
    const from = destination.current ?? list.scrollTop
    const target = listTopShowing(row, list, from)
    if (target === from) return
    if (prefersReducedMotion()) {
      list.scrollTop = target
      return
    }
    if (destination.current === null) listTop.jump(list.scrollTop)
    destination.current = target
    animate(listTop, target, { ...LIST_GLIDE, onUpdate: (top) => { list.scrollTop = top }, onComplete: () => { destination.current = null } })
  })
  useEffect(() => { follow() }, [activePath])

  useEffect(() => {
    // Around the scroller, so the scrollbar's thumb beside it counts too
    const area = scrollerRef.current?.closest("nav")
    const stop = () => {
      listTop.stop()
      destination.current = null
    }
    for (const event of USER_EVENTS) area?.addEventListener(event, stop, { capture: true, passive: true })
    return () => {
      stop()
      for (const event of USER_EVENTS) area?.removeEventListener(event, stop, { capture: true })
    }
  }, [scrollerRef, listTop])
}

// Memoized, the tree is costly to build: keep `files`, `onSelect` and `notesByPath` stable, else every arriving patch
// renders it again
export const ChangedFiles = memo(function ChangedFiles({ files, activePath, onSelect, root, notesByPath, scrollerRef, hidesLabel }: {
  files: ChangedFile[]; activePath: string | null; onSelect: (path: string) => void; root: string; notesByPath: Map<string, ReviewNote[]>
  /** The element in a `nav` that scrolls the list. */
  scrollerRef: RefObject<HTMLElement | null>
  hidesLabel?: boolean
}) {
  const controller = useFileTree({ defaultExpanded: useMemo(() => folderIds(files), [files]) })
  const [filter, setFilter] = useState("")
  const hasFilter = files.length >= FILTER_MIN_FILES
  const wanted = hasFilter ? filter.trim().toLowerCase() : ""
  const shown = useMemo(() => wanted ? files.filter((file) => file.path.toLowerCase().includes(wanted)) : files, [files, wanted])
  const items = useMemo(() => buildTree(shown, onSelect, notesByPath), [shown, onSelect, notesByPath])
  useFollowedFile(scrollerRef, activePath, wanted !== "")
  return <>
    {hasFilter && <div className="mb-2 flex h-7 items-center gap-1.5 rounded-lg bg-hover pl-2 text-ink-faint focus-within:text-ink-muted">
      <Search aria-hidden className="h-3 w-3 shrink-0" />
      <input aria-label="Filter changed files" placeholder="Filter files" value={filter} onChange={(event) => setFilter(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && shown[0]) onSelect(shown[0].path)
          if (event.key !== "Escape" || !filter) return
          event.stopPropagation()
          setFilter("")
        }}
        className="min-w-0 flex-1 bg-transparent text-xs text-ink outline-none placeholder:text-ink-faint" />
      {filter && <IconButton icon={X} label="Clear filter" onClick={() => setFilter("")} />}
    </div>}
    {wanted && shown.length === 0
      ? <p className="px-2 py-1 text-xs text-ink-faint">No changed file matches</p>
      : <FileTree label={`Changes in ${baseName(root)}`} items={withActiveRow(items, activePath)} controller={controller} hidesLabel={hidesLabel} />}
  </>
})

export function ChangeSummary({ files }: { files: ChangedFile[] }) {
  const totals = files.reduce((sum, file) => ({ added: sum.added + (file.added ?? 0), removed: sum.removed + (file.removed ?? 0) }), { added: 0, removed: 0 })
  const lines = totals.added + totals.removed
  return <div className="px-2 pb-3">
    <p aria-label="Change summary" className="flex items-center gap-2 text-xs tabular-nums text-ink-faint">
      <span className="flex-1">{files.length} {files.length === 1 ? "file" : "files"}</span>
      <LineCountLabel counts={totals} />
    </p>
    {lines > 0 && <div aria-hidden className="mt-2 flex h-1 gap-0.5 overflow-hidden rounded-full">
      {totals.added > 0 && <span className="min-w-1 rounded-full bg-diff-added" style={{ flex: totals.added }} />}
      {totals.removed > 0 && <span className="min-w-1 rounded-full bg-diff-removed" style={{ flex: totals.removed }} />}
    </div>}
  </div>
}
