// The branches of the active chat as a tree in the sidebar: open one, merge it into its parent or delete it.
// A branch whose parent went on past the branch point cannot be merged; a refused merge shows its reason in the row.
"use client"

import { GitMerge, Trash2 } from "lucide-react"
import { useMemo, useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { cn, errorMessage } from "@/lib/utils"
import type { BranchChild, BranchMeta } from "@/lib/domain/histories"
import { useBranches, isAncestorOf } from "@/features/navigation/BranchContext"
import { useDeleteChat } from "@/features/navigation/useDeleteChat"
import { baseName } from "@/lib/paths"

interface BranchNode {
  file: string
  label: string
  qaCount: number
  hasParentDiverged: boolean
  children: BranchNode[]
  /** The question of the parent it was branched at, null for the root. */
  branchIndex: number | null
}

function buildTree(root: string, meta: Record<string, BranchMeta>, pathByChatId: ReadonlyMap<string, string>): BranchNode {
  const visited = new Set<string>()
  function nodeOf(file: string, branchIndex: number | null): BranchNode {
    const isInCycle = visited.has(file)
    visited.add(file)
    const branches = isInCycle ? [] : meta[file]?.children ?? []
    return {
      file,
      label: baseName(file).replace(".json", ""),
      qaCount: meta[file]?.qa_count ?? 0,
      hasParentDiverged: meta[file]?.has_parent_diverged ?? false,
      children: branches.flatMap((branch: BranchChild) => {
        const branchFile = pathByChatId.get(branch.chat_id)
        return branchFile ? [nodeOf(branchFile, branch.branch_message_idx)] : []
      }),
      branchIndex,
    }
  }
  return nodeOf(root, null)
}

interface BranchPoint { index: number; nodes: BranchNode[] }

/** The chat shown in the tab in front and its revealed question. */
interface Active { activeFile: string | null; activeQaIndex: number | null }

function groupByPoint(children: BranchNode[]): BranchPoint[] {
  const byIndex = Map.groupBy(children, (child) => child.branchIndex ?? 0)
  return [...byIndex].sort(([a], [b]) => a - b).map(([index, nodes]) => ({ index, nodes }))
}

function BranchTree({ root, activeFile, activeQaIndex }: Active & { root: BranchNode }) {
  const { onFileClick } = useBranches()
  const points = groupByPoint(root.children)
  if (points.length === 0) return null

  return (
    <div className="relative">
      <div className="absolute left-[11px] top-0 bottom-0 w-px bg-divider pointer-events-none" />
      {points.map((point) => (
        <div key={`${root.file}-${point.index}`}>
          <button
            onClick={() => onFileClick(root.file, point.index)}
            className={cn(
              "relative z-[1] ml-3 px-1 py-0.5 rounded-sm text-[10px] font-mono tabular-nums transition-colors",
              activeFile === root.file && activeQaIndex === point.index
                ? "bg-surface-elevated text-ink font-semibold"
                : "text-ink-muted hover:text-ink hover:bg-surface-elevated/50"
            )}
          >
            @{point.index}
          </button>
          <div className="relative">
            <div className="absolute left-[11px] top-0 bottom-0 w-px bg-divider pointer-events-none" />
            {point.nodes.map((node) => (
              <BranchRow key={node.file} node={node} activeFile={activeFile} activeQaIndex={activeQaIndex} />
            ))}
          </div>
        </div>
      ))}
    </div>
  )
}

function BranchRow({ node, activeFile, activeQaIndex }: Active & { node: BranchNode }) {
  const { onFileClick, mergeBranch } = useBranches()
  const deleteChat = useDeleteChat()
  const [mergeError, setMergeError] = useState("")
  const isActive = activeFile === node.file && activeQaIndex == null
  const hasBranches = node.children.length > 0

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
        !isActive && "hover:bg-surface-elevated/50"
      )}>
        <button
          onClick={() => onFileClick(node.file)}
          className={cn("flex-1 text-left text-[11px] truncate", isActive ? "text-ink font-semibold" : "text-ink-muted hover:text-ink")}
        >
          {node.label}
          {hasBranches && node.qaCount > 0 && <span className="text-ink-muted ml-0.5 text-[10px]">@{node.qaCount - 1}</span>}
        </button>
        {!node.hasParentDiverged && (
          <button aria-label={`Merge ${node.file}`} onClick={() => void merge()} className="p-0.5 rounded text-ink-faint hover:text-ink transition-colors opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 shrink-0">
            <GitMerge className="h-3 w-3" />
          </button>
        )}
        {node.hasParentDiverged && (
          <span className="p-0.5 rounded text-ink-faint/40 shrink-0 cursor-not-allowed opacity-0 group-hover:opacity-100 transition-colors">
            <GitMerge className="h-3 w-3" />
          </span>
        )}
        <button aria-label={`Delete ${node.file}`} onClick={() => deleteChat(node.file)} className="p-0.5 rounded text-ink-faint hover:text-danger transition-colors opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 shrink-0">
          <Trash2 className="h-3 w-3" />
        </button>
      </div>

      <ErrorText className="ml-6 px-1 py-0.5">{mergeError}</ErrorText>

      {hasBranches && (
        <div className="relative ml-6">
          <BranchTree root={node} activeFile={activeFile} activeQaIndex={activeQaIndex} />
        </div>
      )}
    </div>
  )
}

/** The branches of the chat `file`, while it or one of them is the active chat. */
export function ChatBranchPreview({ file, activeFile, activeQaIndex }: Active & { file: string }) {
  const { branchMeta, pathByChatId } = useBranches()
  const metadata = branchMeta[file]
  const hasChildren = (metadata?.children?.length ?? 0) > 0
  const isRelevant = activeFile !== null && (activeFile === file || isAncestorOf(file, activeFile, branchMeta, pathByChatId))
  const tree = useMemo(() => hasChildren && isRelevant ? buildTree(file, branchMeta, pathByChatId) : null,
    [hasChildren, isRelevant, file, branchMeta, pathByChatId])
  return tree ? <BranchTree root={tree} activeFile={activeFile} activeQaIndex={activeQaIndex} /> : null
}
