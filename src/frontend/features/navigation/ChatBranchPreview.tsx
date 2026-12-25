// The branches of the active chat as a tree in the sidebar: open one, merge it into its parent or delete it.
// - A branch whose parent went on past the branch point cannot be merged. The backend refuses a merge this list still offered,
//   and the row says why
// - Works with `BranchContext`, which holds the branch metadata and the actions
"use client"

import { GitMerge, Trash2 } from "lucide-react"
import { useMemo, useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { cn, errorMessage } from "@/lib/utils"
import type { BranchChild, BranchMeta } from "@/lib/domain/histories"
import { useBranches, isAncestorOf } from "@/features/navigation/BranchContext"
import { useDeleteChat } from "@/features/navigation/useDeleteChat"
import { baseName } from "@/lib/paths"

interface Node {
  file: string
  label: string
  qaCount: number
  parentQaCount: number
  children: Node[]
  branchIdx: number | null
}

/** Build the branch tree under `root`, skipping children with no loaded meta. */
function buildTree(root: string, meta: Record<string, BranchMeta>, chatIdMap: Map<string, string>): Node {
  const seen = new Set<string>()
  function walk(file: string, parentQaCount: number = 0): Node {
    const label = baseName(file).replace(".json", "")
    // Cycle guard: a file already visited becomes an empty leaf
    if (seen.has(file)) return { file, label, qaCount: 0, parentQaCount: 0, children: [], branchIdx: null }
    seen.add(file)
    const m = meta[file]
    const qa = m?.qa_count ?? 0
    return {
      file,
      label,
      qaCount: qa,
      parentQaCount,
      children: (m?.children ?? []).flatMap((c: BranchChild) => {
        const cf = chatIdMap.get(c.chat_id)
        if (!cf || !meta[cf]) return []
        return [{ ...walk(cf, qa), branchIdx: c.branch_message_idx }]
      }),
      branchIdx: null,
    }
  }
  return walk(root)
}

type Point = { idx: number; nodes: Node[] }

/** The chat shown in the tab in front and its revealed question. */
interface Active { activeFile: string | null; activeQaIndex: number | null }

function groupByPoint(children: Node[]): Point[] {
  const m = new Map<number, Node[]>()
  for (const c of children) {
    // Children without a branch point group under 0
    const k = c.branchIdx ?? 0
    if (!m.has(k)) m.set(k, [])
    m.get(k)!.push(c)
  }
  return [...m.entries()].sort(([a], [b]) => a - b).map(([idx, nodes]) => ({ idx, nodes }))
}

function BranchTree({ root, activeFile, activeQaIndex }: Active & { root: Node }) {
  const { onFileClick } = useBranches()
  const points = groupByPoint(root.children)
  if (points.length === 0) return null

  return (
    <div className="relative">
      <div className="absolute left-[11px] top-0 bottom-0 w-px bg-divider pointer-events-none" />
      {points.map((pt) => (
        <div key={`${root.file}-${pt.idx}`}>
          <button
            onClick={() => onFileClick(root.file, pt.idx)}
            className={cn(
              "relative z-[1] ml-3 px-1 py-0.5 rounded-sm text-[10px] font-mono tabular-nums transition-colors",
              activeFile === root.file && activeQaIndex === pt.idx
                ? "bg-surface-elevated text-ink font-semibold"
                : "text-ink-muted hover:text-ink hover:bg-surface-elevated/50"
            )}
          >
            @{pt.idx}
          </button>
          <div className="relative">
            <div className="absolute left-[11px] top-0 bottom-0 w-px bg-divider pointer-events-none" />
            {pt.nodes.map((n) => (
              <BranchRow key={n.file} node={n} activeFile={activeFile} activeQaIndex={activeQaIndex} />
            ))}
          </div>
        </div>
      ))}
    </div>
  )
}

function BranchRow({ node, activeFile, activeQaIndex }: Active & { node: Node }) {
  const { onFileClick, mergeBranch } = useBranches()
  const deleteChat = useDeleteChat()
  const [mergeError, setMergeError] = useState("")
  const isActive = activeFile === node.file && activeQaIndex == null
  const hasKids = node.children.length > 0
  // Merge is blocked once the parent has advanced past the branch point
  const mergeBlocked = node.branchIdx != null && node.parentQaCount > node.branchIdx + 1

  const merge = async () => {
    setMergeError("")
    try {
      await mergeBranch(node.file)
    } catch (cause) {
      setMergeError(errorMessage(cause, "Could not merge the branch"))
    }
  }

  return (
    <div className="relative">
      <div className="absolute left-[11px] top-2 h-px w-[10px] bg-divider pointer-events-none" />
      <div className={cn(
        "group ml-6 flex items-center gap-1.5 py-0.5 pr-1 rounded-sm transition-colors relative z-[1]",
        isActive ? "bg-surface-elevated" : "hover:bg-surface-elevated/50"
      )}>
        <button
          onClick={() => onFileClick(node.file)}
          className={cn("flex-1 text-left text-[11px] truncate", isActive ? "text-ink font-semibold" : "text-ink-muted hover:text-ink")}
        >
          {node.label}
          {hasKids && node.qaCount > 0 && <span className="text-ink-muted ml-0.5 text-[10px]">@{node.qaCount - 1}</span>}
        </button>
        {!mergeBlocked && (
          <button aria-label={`Merge ${node.file}`} onClick={() => void merge()} className="p-0.5 rounded text-ink-faint hover:text-ink transition-colors opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 shrink-0">
            <GitMerge className="h-3 w-3" />
          </button>
        )}
        {mergeBlocked && (
          <span className="p-0.5 rounded text-ink-faint/40 shrink-0 cursor-not-allowed opacity-0 group-hover:opacity-100 transition-colors">
            <GitMerge className="h-3 w-3" />
          </span>
        )}
        <button aria-label={`Delete ${node.file}`} onClick={() => deleteChat(node.file)} className="p-0.5 rounded text-ink-faint hover:text-danger transition-colors opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 shrink-0">
          <Trash2 className="h-3 w-3" />
        </button>
      </div>

      <ErrorText className="ml-6 px-1 py-0.5">{mergeError}</ErrorText>

      {hasKids && (
        <div className="relative ml-6">
          <BranchTree root={node} activeFile={activeFile} activeQaIndex={activeQaIndex} />
        </div>
      )}
    </div>
  )
}

/** Show the active chat's branch genealogy before its standard tree row. */
export function ChatBranchPreview({ file, activeFile, activeQaIndex }: Active & { file: string }) {
  const { branchMeta, chatIdMap } = useBranches()
  const metadata = branchMeta[file]
  const hasChildren = (metadata?.children?.length ?? 0) > 0
  const isRelevant = activeFile === file || isAncestorOf(activeFile, file, branchMeta, chatIdMap)
  const tree = useMemo(() => hasChildren && isRelevant ? buildTree(file, branchMeta, chatIdMap) : null,
    [hasChildren, isRelevant, file, branchMeta, chatIdMap])
  return tree ? <BranchTree root={tree} activeFile={activeFile} activeQaIndex={activeQaIndex} /> : null
}
