// The changed files of a diff as a tree with status, line counts and note counts, and their totals.
// - Building the tree costs time per changed file, so it is memoized: callers keep `files`, `onSelect` and `notesByPath`
//   stable across renders, else every arriving patch renders it again
// - Used by DiffSurface, drawn by the shared FileTree
import { memo, useEffect, useRef, useState } from "react"
import { MessageSquare, Search, X } from "lucide-react"
import { FileTree, type FileTreeItem } from "@/components/ui/file-tree/FileTree"
import { useFileTree } from "@/components/ui/file-tree/useFileTree"
import { IconButton } from "@/components/ui/IconButton"
import type { DiffStatus, RootDiffFiles } from "@/lib/domain/files"
import { baseName } from "@/lib/paths"
import { cn } from "@/lib/utils"
import type { ReviewNote } from "./review"

type ChangedFile = RootDiffFiles["files"][number]
type LineCounts = { added: number; removed: number }

const STATUS_BADGE: Record<DiffStatus, string> = { modified: "M", added: "A", deleted: "D", renamed: "R", untracked: "U", conflict: "C" }

const STATUS_TONE: Partial<Record<DiffStatus, string>> = { added: "text-diff-added", untracked: "text-diff-added", deleted: "text-diff-removed", conflict: "text-diff-removed" }

/** From this many files on, the tree has a filter. */
const FILTER_MIN_FILES = 8

/** Counts arrive with the file list, null for files without a text diff. */
function fileCounts(file: ChangedFile): LineCounts | null {
  return file.added === null || file.removed === null ? null : { added: file.added, removed: file.removed }
}

export function LineCountLabel({ counts }: { counts: LineCounts }) {
  return <>
    <span className="text-diff-added">+{counts.added}</span>
    <span className="text-diff-removed">−{counts.removed}</span>
  </>
}

/** Nest changed files under their directories, folder ids are `dir:<path>`. */
function buildTree(files: ChangedFile[], activePath: string | null, select: (path: string) => void, notesByPath: Map<string, ReviewNote[]>): FileTreeItem<string>[] {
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
      id: file.path, label: parts[parts.length - 1], type: "element", badge: <span title={file.status} className={cn("font-medium", STATUS_TONE[file.status])}>{STATUS_BADGE[file.status]}</span>,
      meta: (counts || noteCount > 0) && <>
        {noteCount > 0 && <span aria-label={`${noteCount} notes`} className="flex items-center gap-0.5 text-ink-muted"><MessageSquare className="h-2.5 w-2.5" />{noteCount}</span>}
        {counts && <LineCountLabel counts={counts} />}
      </>,
      isActive: file.path === activePath, onSelect: () => select(file.path),
    })
  }
  return compactFolders(roots)
}

/** Merge chains of folders holding only one folder into a single `a/b/c` row, the row keeps the deepest id. */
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

function folderIds(files: ChangedFile[]): string[] {
  return files.flatMap((file) => file.path.split("/").slice(0, -1).map((_, depth, parts) => `dir:${parts.slice(0, depth + 1).join("/")}`))
}

/** Memoized: renders again only when a prop changes, so arriving patches skip the tree. */
export const ChangedFiles = memo(function ChangedFiles({ files, activePath, onSelect, root, notesByPath, hidesLabel }: {
  files: ChangedFile[]; activePath: string | null; onSelect: (path: string) => void; root: string; notesByPath: Map<string, ReviewNote[]>; hidesLabel?: boolean
}) {
  const controller = useFileTree({ defaultExpanded: folderIds(files) })
  const [filter, setFilter] = useState("")
  const tree = useRef<HTMLDivElement>(null)
  // The list follows the reader through the diff
  useEffect(() => {
    tree.current?.querySelector('[aria-current="page"]')?.scrollIntoView?.({ block: "nearest" })
  }, [activePath])
  const hasFilter = files.length >= FILTER_MIN_FILES
  const wanted = hasFilter ? filter.trim().toLowerCase() : ""
  const shown = wanted ? files.filter((file) => file.path.toLowerCase().includes(wanted)) : files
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
      : <div ref={tree}><FileTree label={`Changes in ${baseName(root)}`} items={buildTree(shown, activePath, onSelect, notesByPath)} controller={controller} hidesLabel={hidesLabel} /></div>}
  </>
})

/** Pull-request style totals: changed files, added and removed lines, and a bar of their shares. */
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
