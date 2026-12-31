// A tree of nested rows with selection, drag and drop, menus and inline create and rename forms.
// New `items` render only the rows whose item is another object, so a caller that keeps the unchanged ones pays for the changes alone.
"use client"

import { createContext, memo, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type ElementType, type KeyboardEvent as ReactKeyboardEvent, type ReactNode, type RefObject } from "react"
import { ChevronDown, ChevronRight, Ellipsis, Plus, Trash2 } from "lucide-react"
import { AnimatePresence, motion, useReducedMotion } from "framer-motion"
import { Collapse, COLLAPSE_TRANSITION } from "@/components/ui/Collapse"
import type { DiffStatus } from "@/lib/domain/files"
import { cn, errorMessage, toggled } from "@/lib/utils"
import { ErrorText } from "@/components/ui/ErrorText"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { MenuPopover } from "@/components/ui/MenuPopover"
import { Skeleton } from "@/components/ui/Skeleton"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { INDENT_PX, TreeChevron, TreeElbow, TreeGuide, TreeStem, textStartPx } from "@/components/ui/TreeGuides"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"
import { useRequiredContext } from "@/hooks/useRequiredContext"
import type { FileBranchController } from "./useFileTree"
import type { InlineRename } from "./useInlineRename"

/** A second input of a create form, e.g. the branch a new worktree starts from. */
export interface FileTreeCreateChoice {
  label: string
  options: string[]
  initial: string
  /** Floating only: why options are missing, shown below them. */
  error?: string
  /** The choice is made in a window before the name is typed, instead of in an inline select. */
  floating?: boolean
  /** Floating only: the further choice an option opens, e.g. the template after "LaTeX". */
  then?: Record<string, FileTreeCreateChoice>
}

type FileTreeCreateAction =
  | {
    label: string
    placeholder: string
    choice?: FileTreeCreateChoice
    /** `subchoice` is the pick of the `then` choice of `choice`, when it had one. */
    onSubmit: (name: string, choice?: string, subchoice?: string) => Promise<void>
  }
  | {
    label: string
    onClick: () => void | Promise<void>
  }

export interface FileTreeItem<T = unknown> {
  id: string
  label: string
  /** Faint text before the label, e.g. a tab's project and category. */
  prefix?: string
  /** For screen readers, e.g. a tab's latest activity. */
  description?: string
  type: "root" | "folder" | "element"
  data?: T
  children?: FileTreeItem<T>[]
  /** Branches with an `icon` shown as a strip above `children`, e.g. a project's chats: one open at a time, its contents below the strip. One of type "element" is a button: it runs its `onSelect`, lit while `isActive`. */
  sections?: FileTreeItem<T>[]
  /** Children shown before a "Show more" row; one holding the active item always shows. */
  childLimit?: number
  isActive?: boolean
  badge?: ReactNode
  /** Replaces the chevron of a branch. */
  icon?: ElementType
  /** Shows a folder as a chevron with its child count; `label` is then only its accessible name. */
  chevronOnly?: boolean
  /** A mark on a section's icon, e.g. the most pressing state of its sessions. */
  signal?: ReactNode
  /** At the row's end, e.g. line change counts. */
  meta?: ReactNode
  /** Git state of a file, "dirty" for a folder holding changes. */
  git?: DiffStatus | "dirty"
  draggable?: boolean
  /** Matched against `accepts` of drop targets. Default "item". */
  dragKind?: string
  multiSelect?: boolean
  onSelect?: () => void
  /** Double-click renames the row in place. */
  rename?: InlineRename
  onDelete?: () => void
  /** Shown under the row or, of a section, above its children, e.g. an inline confirmation. */
  detail?: ReactNode
  create?: FileTreeCreateAction
  /** The first shows on hover (beside `create` only when it is the sole other action), the rest go into the "…" menu. */
  actions?: {
    /** Accessible name, e.g. "Archive gigachad-bot". */
    label: string
    /** Visible text in the "…" menu, e.g. "Archive". Default `label`. */
    menuLabel?: string
    icon: ElementType
    onClick: () => void
    /** Destructive: only in the menu, last. */
    danger?: boolean
    /** Never in the "…" menu. */
    inline?: boolean
  }[]
  onMoveHere?: (id: string) => Promise<void>
  /** Drag kinds `onMoveHere` takes. Default ["item"]. */
  accepts?: string[]
  onDropFiles?: (paths: string[]) => Promise<void>
}

interface FileTreeProps<T> {
  items: FileTreeItem<T>[]
  controller: FileBranchController
  label: string
  loading?: boolean
  create?: FileTreeCreateAction
  headerActions?: ReactNode
  /** A new function renders every row again. */
  renderBeforeItem?: (item: FileTreeItem<T>) => ReactNode
  onMoveToRoot?: (id: string) => Promise<void>
  /** `label` only names the tree for screen readers. */
  hidesLabel?: boolean
}

const FILE_DRAG_TYPE = "application/x-file-tree-ids"
// Drag data is unreadable before the drop, so the kind travels as a data type name, which is readable.
const DRAG_KIND_TYPE_PREFIX = "application/x-file-tree-kind-"
export const DEFAULT_DRAG_KIND = "item"

const carriesKind = (types: readonly string[], accepted: string[] = [DEFAULT_DRAG_KIND]) =>
  accepted.some((kind) => types.includes(DRAG_KIND_TYPE_PREFIX + kind))
const GIT_TONE: Record<NonNullable<FileTreeItem["git"]>, string> = {
  modified: "text-git-modified", renamed: "text-git-modified", dirty: "text-git-modified",
  added: "text-diff-added", untracked: "text-diff-added", deleted: "text-danger", conflict: "text-danger",
}
const GIT_MARK: Record<Exclude<NonNullable<FileTreeItem["git"]>, "dirty">, string> = { modified: "M", added: "A", untracked: "U", deleted: "D", renamed: "R", conflict: "!" }
const INDENT_BASE = 8
const indentPx = (depth: number) => INDENT_BASE + depth * INDENT_PX
/** Where the text of a row at `depth` starts, for blocks below it. */
const textIndentPx = (depth: number) => INDENT_BASE + textStartPx(depth + 1)
// An open menu keeps the actions shown and may overflow the row; touch screens cannot hover and always show them
const ACTIONS_CLASS = "flex shrink-0 items-center gap-0.5 max-w-0 overflow-hidden opacity-0 transition-opacity group-hover/row:max-w-32 group-hover/row:opacity-100 group-focus-within/row:max-w-32 group-focus-within/row:opacity-100 has-[[aria-expanded=true]]:max-w-32 has-[[aria-expanded=true]]:overflow-visible has-[[aria-expanded=true]]:opacity-100 [@media(hover:none)]:max-w-32 [@media(hover:none)]:opacity-100"
const ACTION_CLASS = "shrink-0 rounded p-1 text-ink-faint hover:text-ink"

/** A row's small icon button. */
export function TreeActionButton({ icon: Icon, label, onClick, disabled, danger }: {
  icon: ElementType
  label: string
  onClick: () => void
  disabled?: boolean
  danger?: boolean
}) {
  return <button type="button" aria-label={label} disabled={disabled} onClick={onClick}
    className={cn(ACTION_CLASS, "disabled:pointer-events-none disabled:opacity-40", danger && "hover:text-danger")}>
    <Icon aria-hidden className="h-3 w-3" />
  </button>
}
const MENU_ITEM_CLASS = "flex h-7 w-full items-center gap-2 rounded-md px-2 text-left text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink focus:bg-hover focus:text-ink focus:outline-none"

/** Rows are as dense as in the other trees; fingers need more room. */
const ROW_HEIGHT = "h-5 [@media(hover:none)]:h-7"
const ROOT_ROW_HEIGHT = "h-7"

type RowAction = NonNullable<FileTreeItem["actions"]>[number]

/** Moves the focus `step` places on among the `selector` elements of the handling element, round the ends. */
function moveFocus(event: ReactKeyboardEvent<HTMLElement>, selector: string, step: 1 | -1) {
  const targets = [...event.currentTarget.querySelectorAll<HTMLElement>(selector)]
  const at = targets.indexOf(document.activeElement as HTMLElement)
  if (at < 0) return
  event.preventDefault()
  targets[(at + step + targets.length) % targets.length].focus()
}

/** A row's actions by where they show, without `onDelete`. */
function splitActions<T>(item: FileTreeItem<T>): { inline: RowAction[]; menu: RowAction[] } {
  const actions = item.actions ?? []
  const pinned = actions.filter((action) => action.inline && !action.danger)
  const rest = actions.filter((action) => !pinned.includes(action))
  const first = pinned.length === 0 && rest[0] && !rest[0].danger && (!item.create || rest.length === 1) ? rest[0] : undefined
  return { inline: first ? [first] : pinned, menu: first ? rest.slice(1) : rest }
}

/** Children `item` renders: up to `childLimit` unless `uncapped`, plus any later child holding the active item. */
function visibleChildren<T>(item: FileTreeItem<T>, uncapped: boolean): FileTreeItem<T>[] {
  const children = item.children ?? []
  if (uncapped || item.childLimit == null) return children
  const limit = item.childLimit
  return children.filter((child, index) => index < limit || holdsActive(child))
}

function holdsActive<T>(item: FileTreeItem<T>): boolean {
  return Boolean(item.isActive) || (item.children ?? []).some(holdsActive)
}

/** Ids of the visible multi-select rows, from top to bottom. */
function selectableIds<T>(items: FileTreeItem<T>[], controller: FileBranchController, uncappedIds: ReadonlySet<string>): string[] {
  return items.flatMap((item) => [
    ...(item.multiSelect ? [item.id] : []),
    ...(item.children && controller.isExpanded(item.id) ? selectableIds([
      ...(item.sections ?? []).filter((section) => controller.isExpanded(section.id)).slice(0, 1).flatMap((section) => visibleChildren(section, uncappedIds.has(section.id))),
      ...visibleChildren(item, uncappedIds.has(item.id)),
    ], controller, uncappedIds) : []),
  ])
}

/** An open create form, `parentId` null at the top of the tree. */
interface Creation {
  parentId: string | null
  action: Extract<FileTreeCreateAction, { onSubmit: unknown }>
}

/** What a drop runs, of a row or of the space below the rows. */
type DropActions = Pick<FileTreeItem, "onDropFiles" | "onMoveHere">

const ROW_MOTION = { initial: { height: 0, opacity: 0 }, animate: { height: "auto", opacity: 1, transitionEnd: { overflow: "visible" } }, exit: { height: 0, opacity: 0, overflow: "hidden" }, transition: COLLAPSE_TRANSITION }
const NO_ROW_MOTION = { initial: false as const, animate: undefined, exit: undefined, transition: undefined }

/** The state all rows share and what they do with it. The object stays the same until that state changes, new `items` do not count. */
function useTreeState({ items, controller, renderBeforeItem }: {
  items: FileTreeItem[]
  controller: FileBranchController
  renderBeforeItem?: (item: FileTreeItem) => ReactNode
}) {
  const [creation, setCreation] = useState<Creation | null>(null)
  const [actionError, setActionError] = useState("")
  const [renameError, setRenameError] = useState<{ id: string; message: string } | null>(null)
  const [dragOverId, setDragOverId] = useState<string | null>(null)
  const [selectedIds, setSelectedIds] = useState<Set<string>>(() => new Set())
  const selectionAnchorId = useRef<string | null>(null)
  const [uncappedIds, setUncappedIds] = useState<ReadonlySet<string>>(() => new Set())
  const rowMotion = useReducedMotion() ? NO_ROW_MOTION : ROW_MOTION
  const shownItems = useRef(items)
  useLayoutEffect(() => { shownItems.current = items }, [items])

  return useMemo(() => {
    const toggleCap = (id: string) => setUncappedIds((current) => toggled(current, id))
    const endCreate = (ended: Creation) => setCreation((current) => current === ended ? null : current)

    const startCreate = async (parentId: string | null, action: FileTreeCreateAction) => {
      setActionError("")
      if (parentId) controller.expand(parentId)
      if ("onSubmit" in action) {
        setCreation({ parentId, action })
        return
      }
      try { await action.onClick() }
      catch (error) { setActionError(errorMessage(error, "Could not create this item")) }
    }

    const handleSelect = (item: FileTreeItem, event: React.MouseEvent) => {
      if (item.multiSelect) {
        if (event.ctrlKey || event.metaKey) {
          setSelectedIds(toggled(selectedIds, item.id))
          selectionAnchorId.current = item.id
          return
        }
        if (event.shiftKey) {
          const visible = selectableIds(shownItems.current, controller, uncappedIds)
          const clickedIndex = visible.indexOf(item.id)
          const anchorIndex = visible.indexOf(selectionAnchorId.current ?? item.id)
          const from = anchorIndex < 0 ? clickedIndex : Math.min(anchorIndex, clickedIndex)
          const to = anchorIndex < 0 ? clickedIndex : Math.max(anchorIndex, clickedIndex)
          setSelectedIds(new Set(visible.slice(from, to + 1)))
          return
        }
        setSelectedIds(new Set([item.id]))
        selectionAnchorId.current = item.id
      }
      if (item.onSelect) {
        if (item.type !== "element") controller.expand(item.id)
        item.onSelect()
      } else if (item.type !== "element") {
        controller.toggleBranch(item.id)
      }
    }

    const handleDragStart = (event: React.DragEvent, item: FileTreeItem) => {
      if (item.multiSelect) {
        const ids = selectedIds.has(item.id) ? [...selectedIds] : [item.id]
        if (!selectedIds.has(item.id)) setSelectedIds(new Set(ids))
        event.dataTransfer.setData(FILE_DRAG_TYPE, JSON.stringify(ids))
        event.dataTransfer.effectAllowed = "copyMove"
      } else {
        event.dataTransfer.setData("text/plain", item.id)
        event.dataTransfer.setData(DRAG_KIND_TYPE_PREFIX + (item.dragKind ?? DEFAULT_DRAG_KIND), "")
        event.dataTransfer.effectAllowed = "move"
      }
    }

    const handleDrop = async (event: React.DragEvent, target: DropActions) => {
      event.preventDefault()
      event.stopPropagation()
      setDragOverId(null)
      setActionError("")
      try {
        const files = event.dataTransfer.getData(FILE_DRAG_TYPE)
        if (files) {
          await target.onDropFiles?.(JSON.parse(files) as string[])
        } else {
          const id = event.dataTransfer.getData("text/plain")
          if (id) await target.onMoveHere?.(id)
        }
      } catch (error) {
        setActionError(errorMessage(error, "Could not move this item"))
      }
    }

    const dropTarget = (item: FileTreeItem) => ({
      onDragOver: (event: React.DragEvent) => {
        event.stopPropagation()
        const files = event.dataTransfer.types.includes(FILE_DRAG_TYPE)
        if (files ? !item.onDropFiles : !item.onMoveHere || !carriesKind(event.dataTransfer.types, item.accepts)) return
        event.preventDefault()
        event.dataTransfer.dropEffect = files ? "copy" : "move"
        setDragOverId(item.id)
      },
      onDragLeave: () => setDragOverId(null),
      onDrop: (event: React.DragEvent) => { void handleDrop(event, item) },
    })

    return {
      controller, renderBeforeItem, rowMotion, creation, actionError, renameError, dragOverId, selectedIds, uncappedIds,
      setRenameError, toggleCap, startCreate, endCreate, handleSelect, handleDragStart, handleDrop, dropTarget,
    }
  }, [controller, renderBeforeItem, rowMotion, creation, actionError, renameError, dragOverId, selectedIds, uncappedIds])
}

const TreeContext = createContext<ReturnType<typeof useTreeState> | null>(null)
const useTree = () => useRequiredContext(TreeContext, "A tree row must be inside FileTree")

const NO_ANCESTORS: ReadonlySet<string> = new Set()

/** `ancestors` with `id`, the same set until one of them changes. */
const useAncestorsWith = (ancestors: ReadonlySet<string>, id: string): ReadonlySet<string> => useMemo(() => new Set(ancestors).add(id), [ancestors, id])

/** The rows of `nodes`, without one that lies below itself. */
function TreeRows({ nodes, depth, ancestors }: { nodes: FileTreeItem[]; depth: number; ancestors: ReadonlySet<string> }) {
  const shown = nodes.filter((item) => !ancestors.has(item.id))
  // Rows move no other row by `layout`, and a presence that affects layout would render each again with its siblings
  return <AnimatePresence initial={false} presenceAffectsLayout={false}>
    {shown.map((item, index) => <TreeRow key={item.id} item={item} depth={depth} isLast={index === shown.length - 1} ancestors={ancestors} />)}
  </AnimatePresence>
}

const TreeRow = memo(function TreeRow({ item, depth, isLast, ancestors }: { item: FileTreeItem; depth: number; isLast: boolean; ancestors: ReadonlySet<string> }) {
  const { controller, renderBeforeItem, rowMotion, renameError, dragOverId, selectedIds, setRenameError, startCreate, handleSelect, handleDragStart, dropTarget } = useTree()
  const descriptionId = useId()
  const isRoot = item.type === "root"
  const height = isRoot ? ROOT_ROW_HEIGHT : ROW_HEIGHT
  const branch = item.type !== "element"
  const expanded = branch && controller.isExpanded(item.id)
  // A lone selection is just the last click
  const selected = selectedIds.size > 1 && selectedIds.has(item.id)
  const hasChildrenShown = expanded && Boolean(item.children?.length)
  const disclosure = item.icon
    ? <item.icon className={cn("h-3 w-3 shrink-0 transition-colors", expanded ? "text-ink" : "text-ink-faint")} />
    : <span className="shrink-0"><TreeChevron isOpen={expanded} /></span>
  return <motion.div className="relative" initial={rowMotion.initial} exit={rowMotion.exit} animate={rowMotion.animate} transition={rowMotion.transition}>
    {depth > 0 && !isLast && <TreeGuide left={indentPx(depth - 1)} />}
    {!branch && renderBeforeItem && <div className="relative" style={{ paddingLeft: textIndentPx(depth) }}>
      {depth > 0 && isLast && <TreeGuide left={indentPx(depth - 1)} />}
      {renderBeforeItem(item)}
    </div>}
    <div
      className={cn("group/row relative flex min-w-0 items-center gap-1 rounded-md pr-1 transition-colors hover:bg-hover motion-reduce:transition-none", height,
        dragOverId === item.id && "ring-1 ring-ink-muted bg-surface-elevated",
        item.multiSelect && "select-none")}
      style={{ marginLeft: indentPx(depth) }}
      {...dropTarget(item)}
    >
      {depth > 0 && <TreeElbow isLast={isLast} />}
      {hasChildrenShown && <TreeStem />}
      {branch && item.onSelect && <button
        aria-label={`${expanded ? "Collapse" : "Expand"} ${item.label}`}
        aria-expanded={expanded}
        onClick={() => controller.toggleBranch(item.id)}
        className={cn("flex w-3 shrink-0 items-center text-ink-subtle hover:text-ink", height)}
      >{disclosure}</button>}
      {item.rename?.editing ? <div className={cn("flex min-w-0 flex-1 items-center gap-1", height)}>
        {!(branch && item.onSelect) && (branch ? disclosure : <span className="w-3 shrink-0" />)}
        <RenameInput label={item.label} rename={item.rename}
          onError={(message) => setRenameError(message ? { id: item.id, message } : null)} />
      </div> : <button
        aria-expanded={branch && !item.onSelect ? expanded : undefined}
        aria-current={!branch && item.isActive ? "page" : undefined}
        aria-describedby={item.description ? descriptionId : undefined}
        draggable={item.draggable || item.multiSelect}
        onDragStart={(event) => handleDragStart(event, item)}
        onClick={(event) => handleSelect(item, event)}
        onDoubleClick={item.rename?.start}
        className={cn("flex min-w-0 flex-1 items-center gap-1 rounded text-left", isRoot ? "text-xs" : "text-[10px]", height,
          item.isActive ? "font-medium text-ink" : "text-ink-muted hover:text-ink")}
      >
        {item.chevronOnly ? <span className="flex items-center gap-2 text-ink-faint">
          <ChevronDown aria-hidden className={cn("h-3 w-3 shrink-0 transition-transform", expanded && "rotate-180")} />
          <span aria-hidden className="px-1 text-[10px] tabular-nums">{item.children?.length}</span>
          <span className="sr-only">{item.label}</span>
        </span> : <>
        {!(branch && item.onSelect) && (branch ? disclosure : <span className="w-3 shrink-0" />)}
        <span
          data-workspace-highlight={item.type === "element" && item.isActive || selected || undefined}
          className={cn("flex min-w-0 items-center gap-2 rounded px-1 transition-colors motion-reduce:transition-none", selected && "font-medium text-ink")}
        >
          {item.prefix && <span className="-mr-1 min-w-0 shrink-[2] truncate text-ink-faint">{`${item.prefix} `}</span>}
          <span className={cn("truncate", item.git && GIT_TONE[item.git])}>{item.label}</span>
          {item.badge != null && <span className="shrink-0 text-[10px] text-ink-faint">{item.badge}</span>}
        </span>
        {item.meta != null && <span className="ml-auto flex shrink-0 gap-1.5 text-[10px] tabular-nums">{item.meta}</span>}
        {item.git && item.git !== "dirty" && <span aria-label={`Git: ${item.git}`} className={cn("shrink-0 text-[10px] font-medium", item.meta == null && "ml-auto", GIT_TONE[item.git])}>{GIT_MARK[item.git]}</span>}
        </>}
      </button>}
      {item.description && <span id={descriptionId} className="sr-only">{item.description}</span>}
      {!item.rename?.editing && <RowActions item={item} onCreate={() => { void startCreate(item.id, item.create!) }} />}
    </div>
    {renameError?.id === item.id && item.rename?.editing && <div style={{ marginLeft: textIndentPx(depth) }}>
      <ErrorText className="px-1 py-0.5">{renameError.message}</ErrorText>
    </div>}
    {item.detail && <div style={{ marginLeft: textIndentPx(depth) }}>{item.detail}</div>}
    <Collapse open={expanded} role="group" aria-label={`${item.label} contents`}>
      {item.sections?.length ? <TreeSections parent={item} sections={item.sections} depth={depth + 1} ancestors={ancestors} /> : null}
      <TreeContents item={item} depth={depth} ancestors={ancestors} showEmpty={!item.sections?.length} />
    </Collapse>
  </motion.div>
})

/** What lies under an open branch: its children or "Empty", "Show more" and its create form. */
function TreeContents({ item, depth, ancestors, showEmpty = true }: { item: FileTreeItem; depth: number; ancestors: ReadonlySet<string>; showEmpty?: boolean }) {
  const { creation, uncappedIds, toggleCap, endCreate } = useTree()
  const childAncestors = useAncestorsWith(ancestors, item.id)
  return <>
    <TreeRows nodes={visibleChildren(item, uncappedIds.has(item.id))} depth={depth + 1} ancestors={childAncestors} />
    {showEmpty && item.children?.length === 0 && creation?.parentId !== item.id && <div
      style={{ marginLeft: textIndentPx(depth + 1) }} className={cn("flex items-center px-1 text-[10px] text-ink-faint", ROW_HEIGHT)}>Empty</div>}
    <CapToggle item={item} depth={depth + 1} uncapped={uncappedIds.has(item.id)} onToggle={() => toggleCap(item.id)} />
    {creation?.parentId === item.id && <InlineCreateForm
      action={creation.action} depth={depth + 1}
      onDone={() => endCreate(creation)} onCancel={() => endCreate(creation)}
    />}
  </>
}

/** The strip of a branch's `sections`, with the contents of the open one below. */
function TreeSections({ parent, sections, depth, ancestors }: { parent: FileTreeItem; sections: FileTreeItem[]; depth: number; ancestors: ReadonlySet<string> }) {
  const { controller, dragOverId, dropTarget, startCreate } = useTree()
  const sectionAncestors = useAncestorsWith(ancestors, parent.id)
  const open = sections.find((section) => controller.isExpanded(section.id))
  const toggleSection = (section: FileTreeItem) => {
    controller.set(Object.fromEntries(sections.map((other) => [other.id, other === section && !controller.isExpanded(section.id)])))
  }
  const onKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape" && open) {
      event.stopPropagation()
      toggleSection(open)
      return
    }
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return
    moveFocus(event, "[data-section]", event.key === "ArrowRight" ? 1 : -1)
  }
  const hasChildren = Boolean(parent.children?.length)
  return <div className={cn("relative", hasChildren && "pb-2")}>
    {hasChildren && <TreeGuide left={indentPx(depth - 1)} />}
    <div role="toolbar" aria-label={`${parent.label} sections`} onKeyDown={onKeyDown}
      className={cn("group/row flex min-w-0 items-center gap-1 pr-1", ROOT_ROW_HEIGHT)} style={{ marginLeft: indentPx(depth) - 4 }}>
      {sections.map((section) => {
        const Icon = section.icon ?? ChevronRight
        const isButton = section.type === "element"
        const isOpen = isButton ? section.isActive === true : section === open
        return <button key={section.id} type="button" data-section aria-label={section.label} aria-pressed={isOpen}
          tabIndex={isOpen || (!open && section === sections[0]) ? 0 : -1}
          onClick={() => isButton ? section.onSelect?.() : toggleSection(section)}
          {...dropTarget(section)}
          className={cn("relative shrink-0 rounded-md p-1 transition-colors motion-reduce:transition-none",
            isOpen ? "text-ink" : section.children?.length === 0 ? "text-ink-faint/50 hover:text-ink" : "text-ink-faint hover:text-ink",
            dragOverId === section.id && "ring-1 ring-ink-muted bg-surface-elevated")}>
          <Icon aria-hidden className="h-3 w-3" />
          {section.signal && <span className="absolute right-0 top-0">{section.signal}</span>}
        </button>
      })}
      {open && <span className="ml-1 min-w-0 truncate text-xs text-ink-subtle">{open.label}</span>}
      {open && <span className="ml-auto flex shrink-0 items-center gap-1.5">
        {open.meta != null && <span className="flex shrink-0 gap-1.5 text-[10px] tabular-nums">{open.meta}</span>}
        <RowActions item={open} section onCreate={() => { void startCreate(open.id, open.create!) }} />
      </span>}
    </div>
    {open && <div role="group" aria-label={`${open.label} contents`} className="motion-expand-in">
      {open.detail && <div style={{ marginLeft: textIndentPx(depth) }}>{open.detail}</div>}
      <TreeContents item={open} depth={depth - 1} ancestors={sectionAncestors} />
    </div>}
  </div>
}

/** Shows `items` as a tree. A failed create, move or rename shows its reason in the tree. */
export function FileTree<T>({ items, controller, label, loading, create, headerActions, renderBeforeItem, onMoveToRoot, hidesLabel }: FileTreeProps<T>) {
  // The rows hand each item back as they got it, so they need not know its type
  const tree = useTreeState({ items, controller, renderBeforeItem: renderBeforeItem as ((item: FileTreeItem) => ReactNode) | undefined })
  const { creation, startCreate, endCreate, handleDrop } = tree
  return <TreeContext.Provider value={tree}><div aria-label={label} data-file-tree>
    {!hidesLabel && <div className="group/row flex h-7 items-center justify-between px-2 mb-1">
      <div className="flex items-center gap-1.5">
        <span className="text-xs font-medium text-ink-subtle">{label}</span>
      </div>
      <div className="flex items-center gap-0.5">
        {headerActions}
        {create && <div className={ACTIONS_CLASS}>
          <TreeActionButton icon={Plus} label={create.label} onClick={() => { void startCreate(null, create) }} />
        </div>}
      </div>
    </div>}
    {creation?.parentId === null && <InlineCreateForm action={creation.action} depth={0}
      onDone={() => endCreate(creation)} onCancel={() => endCreate(creation)} />}
    {loading ? <div className="space-y-2 px-2 py-1"><Skeleton className="h-3 w-24" /><Skeleton className="h-3 w-32" /></div>
      : <div className="min-h-2"
        onDragOver={(event) => {
          if (event.target !== event.currentTarget || !onMoveToRoot || !carriesKind(event.dataTransfer.types)) return
          event.preventDefault()
          event.dataTransfer.dropEffect = "move"
        }}
        onDrop={(event) => { if (event.target === event.currentTarget) void handleDrop(event, { onMoveHere: onMoveToRoot }) }}
      ><TreeRows nodes={items} depth={0} ancestors={NO_ANCESTORS} /></div>}
    <ErrorText className="px-2 py-1">{tree.actionError}</ErrorText>
  </div></TreeContext.Provider>
}

function CapToggle<T>({ item, depth, uncapped, onToggle }: {
  item: FileTreeItem<T>
  depth: number
  uncapped: boolean
  onToggle: () => void
}) {
  const total = item.children?.length ?? 0
  if (item.childLimit == null || total <= item.childLimit) return null
  const hidden = total - visibleChildren(item, false).length
  if (!uncapped && hidden === 0) return null
  return <button type="button" onClick={onToggle} style={{ marginLeft: textIndentPx(depth) }}
    className={cn("flex items-center rounded px-1 text-[10px] text-ink-faint hover:text-ink", ROW_HEIGHT)}>
    {uncapped ? "Show less" : `Show ${hidden} more`}
  </button>
}

/** The hover actions of a row or, without delete, of an open section, then its create button. */
function RowActions<T>({ item, section, onCreate }: { item: FileTreeItem<T>; section?: boolean; onCreate: () => void }) {
  const { inline, menu } = splitActions(item)
  const onDelete = section ? undefined : item.onDelete
  const Wrapper = section ? "span" : "div"
  return <>
    {(inline.length > 0 || menu.length > 0 || onDelete) && <Wrapper className={ACTIONS_CLASS}>
      {inline.map((action) => <TreeActionButton key={action.label} icon={action.icon} label={action.label} onClick={action.onClick} />)}
      {menu.length > 0 && <RowMenu label={item.label} actions={menu} />}
      {onDelete && <TreeActionButton icon={Trash2} label={`Delete ${item.label}`} onClick={onDelete} danger />}
    </Wrapper>}
    {item.create && <TreeActionButton icon={Plus} label={item.create.label} onClick={onCreate} />}
  </>
}

function RowMenu({ label, actions }: { label: string; actions: RowAction[] }) {
  const trigger = useRef<HTMLButtonElement>(null)
  return <MenuPopover className="flex" trigger={(open, toggle) => <button ref={trigger} type="button" aria-label={`More actions for ${label}`}
    aria-haspopup="menu" aria-expanded={open} onClick={toggle} className={cn(ACTION_CLASS, open && "text-ink")}>
    <Ellipsis className="h-3 w-3" />
  </button>}>
    {(open, close) => open && <RowMenuList label={label} actions={actions} trigger={trigger} close={close} />}
  </MenuPopover>
}

function RowMenuList({ label, actions, trigger, close }: {
  label: string
  actions: RowAction[]
  trigger: RefObject<HTMLButtonElement | null>
  close: () => void
}) {
  const list = useRef<HTMLDivElement>(null)
  useEffect(() => { list.current?.querySelector<HTMLElement>("[role=menuitem]")?.focus() }, [])
  const onKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape") trigger.current?.focus()
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return
    moveFocus(event, "[role=menuitem]", event.key === "ArrowDown" ? 1 : -1)
  }
  const safe = actions.filter((action) => !action.danger)
  const destructive = actions.filter((action) => action.danger)
  const item = (action: RowAction) => <button key={action.label} type="button" role="menuitem"
    aria-label={action.menuLabel && action.label}
    onClick={() => { close(); action.onClick() }}
    className={cn(MENU_ITEM_CLASS, action.danger && "hover:text-danger focus-visible:text-danger")}>
    <action.icon aria-hidden="true" className="h-3 w-3 shrink-0" />
    <span className="truncate">{action.menuLabel ?? action.label}</span>
  </button>
  return <div ref={list} role="menu" aria-label={`${label} actions`} onKeyDown={onKeyDown}
    className="absolute right-0 top-full z-20 mt-1 w-max min-w-36 max-w-56 rounded-lg bg-surface-elevated p-1 shadow-[var(--shadow-md)]">
    {safe.map(item)}
    {safe.length > 0 && destructive.length > 0 && <div role="separator" className="mx-1 my-1 border-t border-divider/50" />}
    {destructive.map(item)}
  </div>
}

function InlineCreateForm({ action, depth, onDone, onCancel }: {
  action: Extract<FileTreeCreateAction, { onSubmit: unknown }>
  depth: number
  onDone: () => void
  onCancel: () => void
}) {
  const [name, setName] = useState("")
  useEscapeLayer(onCancel)
  const [choice, setChoice] = useState(action.choice?.initial)
  const [subchoice, setSubchoice] = useState<string>()
  /** The choice whose window is open, null once all are made. */
  const [picking, setPicking] = useState<"choice" | "then" | null>(action.choice?.floating ? "choice" : null)
  const thenChoice = choice == null ? undefined : action.choice?.then?.[choice]
  const openChoice = picking === "choice" ? action.choice : picking === "then" ? thenChoice : undefined
  const nameInput = useRef<HTMLInputElement>(null)
  const isNaming = picking === null
  useEffect(() => { if (isNaming) nameInput.current?.focus() }, [isNaming])
  const { run, pending: saving, error } = useAsyncAction(async (chosen: string | undefined, subchosen: string | undefined) => {
    await action.onSubmit(name.trim(), chosen, subchosen)
    onDone()
  }, "Could not create this item")
  const submit = () => {
    if (!name.trim() || saving) return
    void run(choice, thenChoice ? subchoice : undefined)
  }
  const confirmPick = (chosen: string) => {
    const next = picking === "choice" ? action.choice?.then?.[chosen] : undefined
    if (picking === "choice") {
      setChoice(chosen)
      setSubchoice(next?.initial)
    } else {
      setSubchoice(chosen)
    }
    setPicking(next ? "then" : null)
  }
  return <div style={{ marginLeft: textIndentPx(depth) }}>
    <input ref={nameInput} aria-label={action.placeholder} placeholder={action.placeholder} value={name} disabled={saving}
      onChange={(event) => setName(event.target.value)}
      onKeyDown={(event) => {
        if (event.key === "Enter") {
          event.preventDefault()
          submit()
        }
      }}
      className="h-7 w-full bg-transparent text-xs text-ink placeholder:text-ink-faint outline-none"
    />
    {openChoice && <ChoiceWindow key={picking} choice={openChoice}
      initial={(picking === "choice" ? choice : subchoice) ?? openChoice.initial}
      onCancel={onCancel} onConfirm={confirmPick} />}
    {action.choice?.floating && !picking && <div className="text-[10px] text-ink-faint">{thenChoice && subchoice ? `${choice} · ${subchoice}` : choice}</div>}
    {action.choice && !action.choice.floating && choice != null && <div className="flex items-center gap-1 text-[10px] text-ink-faint">
      <span>{action.choice.label}</span>
      <StyledSelect variant="inline" ariaLabel={action.choice.label} value={choice} onChange={setChoice}
        options={action.choice.options.map((option) => ({ value: option, label: option }))}
        className="text-[10px] text-ink-muted hover:text-ink" />
    </div>}
    <ErrorText className="py-1">{error}</ErrorText>
  </div>
}

function ChoiceWindow({ choice, initial, onConfirm, onCancel }: {
  choice: FileTreeCreateChoice
  initial: string
  onConfirm: (chosen: string) => void
  onCancel: () => void
}) {
  const [selected, setSelected] = useState(initial)
  // On the window: the list never has the focus
  useEventListener("window", "keydown", (event) => {
    const backwards = event.key === "ArrowUp" || (event.key === "Tab" && event.shiftKey)
    const forwards = event.key === "ArrowDown" || (event.key === "Tab" && !event.shiftKey)
    if (event.key !== "Enter" && !backwards && !forwards) return
    event.preventDefault()
    event.stopPropagation()
    if (event.key === "Enter") onConfirm(selected)
    else setSelected(choice.options[(choice.options.indexOf(selected) + (backwards ? -1 : 1) + choice.options.length) % choice.options.length])
  }, { capture: true })
  return <FloatingWindow label={choice.label} onClose={onCancel} variant="menu">
    <div role="listbox" aria-label={choice.label} className="flex flex-col">
      {choice.options.map((option) => <div key={option} role="option" aria-selected={option === selected}
        onClick={() => onConfirm(option)}
        className={cn("cursor-pointer rounded-lg px-3 py-1.5 text-sm text-ink-muted", option === selected && "bg-hover text-ink")}>
        {option}
      </div>)}
    </div>
    <ErrorText className="px-3 py-1.5">{choice.error}</ErrorText>
  </FloatingWindow>
}

/** Enter or leaving saves the name, Escape keeps the old one. */
function RenameInput({ label, rename, onError }: { label: string; rename: InlineRename; onError: (message: string) => void }) {
  const [name, setName] = useState(label)
  const [saving, setSaving] = useState(false)
  /** Leaving with this name drops it instead of asking again. */
  const refused = useRef<string | null>(null)
  const input = useRef<HTMLInputElement>(null)
  const stop = () => {
    onError("")
    rename.stop()
  }
  useEscapeLayer(stop)

  useEffect(() => {
    const suffixAt = rename.keepSuffix ? label.lastIndexOf(".") : -1
    input.current?.focus()
    input.current?.setSelectionRange(0, suffixAt > 0 ? suffixAt : label.length)
  }, [label, rename.keepSuffix])

  const save = async (leaving: boolean) => {
    const next = name.trim()
    if (saving) return
    if (!next || next === label || (leaving && next === refused.current)) return stop()
    setSaving(true)
    try {
      await rename.submit(next)
      stop()
    } catch (error) {
      refused.current = next
      onError(errorMessage(error, "Could not rename this item"))
      setSaving(false)
    }
  }

  // Disabled would lose the focus, which a refused name needs for another try
  return <input ref={input} aria-label={`Rename ${label}`} value={name} readOnly={saving} aria-busy={saving}
    onChange={(event) => setName(event.target.value)}
    onKeyDown={(event) => {
      if (event.key !== "Enter") return
      event.preventDefault()
      void save(false)
    }}
    onBlur={() => { void save(true) }}
    className="h-5 min-w-0 flex-1 rounded bg-surface-elevated px-1 text-xs text-ink outline-none ring-1 ring-divider transition-[box-shadow,opacity] focus:ring-divider-strong aria-busy:opacity-60 motion-reduce:transition-none"
  />
}
