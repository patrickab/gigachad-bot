"use client"

import { useEffect, useId, useRef, useState, type ElementType, type KeyboardEvent as ReactKeyboardEvent, type ReactNode, type RefObject } from "react"
import { createPortal } from "react-dom"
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
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"
import type { FileBranchController } from "./useFileTree"
import type { InlineRename } from "./useInlineRename"

/** A second input of a create form, e.g. the branch a new worktree starts from. */
export interface FileTreeCreateChoice {
  label: string
  options: string[]
  initial: string
  /** A window opens first instead of an inline select: Tab cycles the options, Enter picks one and moves on to the name. */
  floating?: boolean
  /** Floating only: picking one of these options opens its own choice next, e.g. the template after "LaTeX". */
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
  /** Screen-reader description of the row, e.g. a tab's latest activity. */
  description?: string
  type: "root" | "folder" | "element"
  data?: T
  children?: FileTreeItem<T>[]
  /**
   * App-made groups shown above `children` as a strip of their icons (e.g. a project's chats, its sessions): one open at a time, its contents below the strip.
   * Each is a branch with an `icon`; its `label`, `meta`, `actions` and `create` show in the strip while it is open.
   */
  sections?: FileTreeItem<T>[]
  /** Children shown before a "Show more" row, a child holding the active item always shows. */
  childLimit?: number
  isActive?: boolean
  badge?: ReactNode
  /** Replaces the chevron of an app-generated branch (worktrees, sessions), marking it apart from the files beside it. */
  icon?: ElementType
  /** A folder shown as a chevron and its child count in the disclosure column, `label` only its accessible name, e.g. a row hiding rarely used entries. */
  chevronOnly?: boolean
  /** A section's live mark on its strip icon, e.g. the most pressing state of its sessions. */
  signal?: ReactNode
  /** Right-aligned row end, e.g. line change counts. The label truncates first. */
  meta?: ReactNode
  /** Git state of a file, or "dirty" for a folder holding changes: tints the label and, for a file, adds a letter at the row end (a folder only gets the tint). */
  git?: DiffStatus | "dirty"
  draggable?: boolean
  /** What dragging this row carries, matched against `accepts` of drop targets. Default "item". */
  dragKind?: string
  multiSelect?: boolean
  onSelect?: () => void
  /** Double-click renames the row in place (`useInlineRename`). */
  rename?: InlineRename
  onDelete?: () => void
  /** Shown under the row, e.g. an inline confirmation. */
  detail?: ReactNode
  create?: FileTreeCreateAction
  /** The first shows inline on hover (beside `create` only when it is the row's sole other action), the rest go into the "…" menu. */
  actions?: {
    /** Accessible name, e.g. "Archive gigachad-bot"; the inline button's only name. */
    label: string
    /** Short visible text in the "…" menu, e.g. "Archive". Default `label`. */
    menuLabel?: string
    icon: ElementType
    onClick: () => void
    /** Destructive: listed last in the menu, with delete. */
    danger?: boolean
    /** Always an inline icon on hover, never in the "…" menu. */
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
  renderBeforeItem?: (item: FileTreeItem<T>) => ReactNode
  onMoveToRoot?: (id: string) => Promise<void>
  /** The label only names the tree for assistive tech, for a tree whose surroundings already show it. */
  hidesLabel?: boolean
  /** Makes the section label a button named `label`, e.g. to open the section's settings. */
  labelAction?: { label: string; onClick: () => void }
}

const FILE_DRAG_TYPE = "application/x-file-tree-ids"
// Drag data is unreadable before the drop, so the kind travels as a data type name, which is readable.
const DRAG_KIND_TYPE_PREFIX = "application/x-file-tree-kind-"
export const DEFAULT_DRAG_KIND = "item"

/** Whether a drag with data `types` carries one of the `accepted` kinds. */
const carriesKind = (types: readonly string[], accepted: string[] = [DEFAULT_DRAG_KIND]) =>
  accepted.some((kind) => types.includes(DRAG_KIND_TYPE_PREFIX + kind))
const GIT_TONE: Record<NonNullable<FileTreeItem["git"]>, string> = {
  modified: "text-[oklch(76%_0.12_80)]", renamed: "text-[oklch(76%_0.12_80)]", dirty: "text-[oklch(76%_0.12_80)]",
  added: "text-diff-added", untracked: "text-diff-added", deleted: "text-danger", conflict: "text-danger",
}
const GIT_MARK: Record<Exclude<NonNullable<FileTreeItem["git"]>, "dirty">, string> = { modified: "M", added: "A", untracked: "U", deleted: "D", renamed: "R", conflict: "!" }
const INDENT_BASE = 8
const INDENT_STEP = 16
// An open "…" menu inside keeps the actions shown and lets the menu overflow the row. Touch screens, which cannot hover, always show them.
const ACTIONS_CLASS = "flex shrink-0 items-center gap-0.5 max-w-0 overflow-hidden opacity-0 transition-opacity group-hover/row:max-w-32 group-hover/row:opacity-100 group-focus-within/row:max-w-32 group-focus-within/row:opacity-100 has-[[aria-expanded=true]]:max-w-32 has-[[aria-expanded=true]]:overflow-visible has-[[aria-expanded=true]]:opacity-100 [@media(hover:none)]:max-w-32 [@media(hover:none)]:opacity-100"
const ACTION_CLASS = "shrink-0 rounded p-1 text-ink-faint hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

/** A sidebar row's small icon action: faint ink, brighter on hover, red on hover when `danger`. */
export function TreeActionButton({ icon: Icon, label, onClick, disabled, danger }: {
  icon: ElementType
  /** Accessible name, the button has no visible text. */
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

/** Rows under a nested branch (depth 2+, e.g. a project's files) sit tighter, so a group reads as one. */
function rowHeight(depth: number): string {
  return depth >= 2 ? "h-6" : "h-7"
}

type RowAction = NonNullable<FileTreeItem["actions"]>[number]

/**
 * A row's hover actions: its first action inline, the rest in the "…" menu. Delete (`onDelete`) stays its own inline button.
 *
 * - An action flagged `inline` is always an inline icon
 * - Beside `create` the first action stays inline only when the menu would hold nothing else
 * - Destructive actions never show inline
 */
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

/** List visible multi-select rows in range-selection order. */
function selectableIds<T>(items: FileTreeItem<T>[], controller: FileBranchController, uncappedIds: ReadonlySet<string>): string[] {
  return items.flatMap((item) => [
    ...(item.multiSelect ? [item.id] : []),
    ...(item.children && controller.isExpanded(item.id) ? selectableIds([
      ...(item.sections ?? []).filter((section) => controller.isExpanded(section.id)).slice(0, 1).flatMap((section) => visibleChildren(section, uncappedIds.has(section.id))),
      ...visibleChildren(item, uncappedIds.has(item.id)),
    ], controller, uncappedIds) : []),
  ])
}

/** Render every hierarchy level with the same indentation, disclosure, selection and action rules. */
export function FileTree<T>({ items, controller, label, loading, create, headerActions, renderBeforeItem, onMoveToRoot, hidesLabel, labelAction }: FileTreeProps<T>) {
  const [creation, setCreation] = useState<{
    parentId: string | null
    action: Extract<FileTreeCreateAction, { onSubmit: unknown }>
  } | null>(null)
  const [actionError, setActionError] = useState("")
  const [renameError, setRenameError] = useState<{ id: string; message: string } | null>(null)
  const [dragOverId, setDragOverId] = useState<string | null>(null)
  const [selectedIds, setSelectedIds] = useState<Set<string>>(() => new Set())
  const selectionAnchorId = useRef<string | null>(null)
  const [uncappedIds, setUncappedIds] = useState<ReadonlySet<string>>(() => new Set())
  const descriptionId = useId()

  const toggleCap = (id: string) => setUncappedIds((current) => toggled(current, id))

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

  const handleSelect = (item: FileTreeItem<T>, event: React.MouseEvent) => {
    if (item.multiSelect) {
      if (event.ctrlKey || event.metaKey) {
        setSelectedIds(toggled(selectedIds, item.id))
        selectionAnchorId.current = item.id
        return
      }
      if (event.shiftKey) {
        const visible = selectableIds(items, controller, uncappedIds)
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

  const handleDragStart = (event: React.DragEvent, item: FileTreeItem<T>) => {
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

  const handleDrop = async (event: React.DragEvent, item?: FileTreeItem<T>) => {
    event.preventDefault()
    event.stopPropagation()
    setDragOverId(null)
    setActionError("")
    try {
      const files = event.dataTransfer.getData(FILE_DRAG_TYPE)
      if (files) {
        await item?.onDropFiles?.(JSON.parse(files) as string[])
      } else {
        const id = event.dataTransfer.getData("text/plain")
        if (id) await (item ? item.onMoveHere?.(id) : onMoveToRoot?.(id))
      }
    } catch (error) {
      setActionError(errorMessage(error, "Could not move this item"))
    }
  }

  /** Drag handlers of a row or section button that takes the drags its `onMoveHere`/`onDropFiles` accept. */
  const dropTarget = (item: FileTreeItem<T>) => ({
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

  // A row added or removed after the tree showed eases in or out; rows present at first render, and a folder's rows as it opens, do not (its `Collapse` does that)
  const reduceMotion = useReducedMotion()
  const rowMotion = reduceMotion
    ? { initial: false as const, animate: undefined, exit: undefined, transition: undefined }
    : { initial: { height: 0, opacity: 0 }, animate: { height: "auto", opacity: 1, transitionEnd: { overflow: "visible" } }, exit: { height: 0, opacity: 0, overflow: "hidden" }, transition: COLLAPSE_TRANSITION }

  const renderItems = (nodes: FileTreeItem<T>[], depth: number, ancestors: ReadonlySet<string> = new Set()): ReactNode => nodes.filter((item) => !ancestors.has(item.id)).map((item) => {
    const branch = item.type !== "element"
    const expanded = branch && controller.isExpanded(item.id)
    // A lone selection is just the last click, so only a Ctrl/Shift multi-selection is shown.
    const selected = selectedIds.size > 1 && selectedIds.has(item.id)
    const paddingLeft = INDENT_BASE + depth * INDENT_STEP
    // A row's icon replaces its chevron, brightening while open.
    const disclosure = item.icon
      ? <item.icon className={cn("h-3 w-3 shrink-0 transition-colors", expanded ? "text-ink" : "text-ink-faint")} />
      : <ChevronRight className={cn("h-3 w-3 shrink-0 transition-transform", expanded && "rotate-90")} />
    return <motion.div key={item.id} initial={rowMotion.initial} exit={rowMotion.exit} animate={rowMotion.animate} transition={rowMotion.transition}>
      {!branch && renderBeforeItem && <div style={{ paddingLeft: paddingLeft + 20 }}>
        {renderBeforeItem(item)}
      </div>}
      <div
        className={cn("group/row flex min-w-0 items-center gap-2 rounded-md pr-1 transition-colors motion-reduce:transition-none", rowHeight(depth),
          dragOverId === item.id && "ring-1 ring-ink-muted bg-surface-elevated",
          item.multiSelect && "select-none")}
        style={{ marginLeft: paddingLeft }}
        {...dropTarget(item)}
      >
        {branch && item.onSelect && <button
          aria-label={`${expanded ? "Collapse" : "Expand"} ${item.label}`}
          aria-expanded={expanded}
          onClick={() => controller.toggleBranch(item.id)}
          className={cn("flex w-3 shrink-0 items-center text-ink-subtle hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted", rowHeight(depth))}
        >{disclosure}</button>}
        {item.rename?.editing ? <div className={cn("flex min-w-0 flex-1 items-center gap-2", rowHeight(depth))}>
          {!(branch && item.onSelect) && (branch ? disclosure : <span className="w-3 shrink-0" />)}
          <RenameInput label={item.label} rename={item.rename}
            onError={(message) => setRenameError(message ? { id: item.id, message } : null)} />
        </div> : <button
          aria-expanded={branch && !item.onSelect ? expanded : undefined}
          aria-current={!branch && item.isActive ? "page" : undefined}
          aria-describedby={item.description ? `${descriptionId}-${item.id}` : undefined}
          draggable={item.draggable || item.multiSelect}
          onDragStart={(event) => handleDragStart(event, item)}
          onClick={(event) => handleSelect(item, event)}
          onDoubleClick={item.rename?.start}
          className={cn("flex min-w-0 flex-1 items-center gap-2 rounded text-left text-xs focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted", rowHeight(depth),
            item.isActive ? "font-medium text-ink" : item.type === "root" || (branch && depth === 0) ? "text-ink-muted hover:text-ink" : branch ? "text-ink-subtle hover:text-ink" : "text-ink-muted hover:text-ink")}
        >
          {item.chevronOnly ? <span className="flex items-center gap-2 text-ink-faint">
            <ChevronDown aria-hidden className={cn("h-3 w-3 shrink-0 transition-transform", expanded && "rotate-180")} />
            <span aria-hidden className="px-1 text-[10px] tabular-nums">{item.children?.length}</span>
            <span className="sr-only">{item.label}</span>
          </span> : <>
          {!(branch && item.onSelect) && (branch ? disclosure : <span className="w-3 shrink-0" />)}
          <span
            data-workspace-highlight={item.type === "element" && item.isActive || selected || undefined}
            className={cn("flex min-w-0 items-center gap-2 rounded px-1 transition-colors motion-reduce:transition-none",
              (item.type === "element" && item.isActive || selected) && "bg-surface-elevated/70")}
          >
            {item.prefix && <span className="-mr-1 min-w-0 shrink-[2] truncate text-ink-faint">{`${item.prefix} `}</span>}
            <span className={cn("truncate", item.git && GIT_TONE[item.git])}>{item.label}</span>
            {item.badge != null && <span className="shrink-0 text-[10px] text-ink-faint">{item.badge}</span>}
          </span>
          {item.meta != null && <span className="ml-auto flex shrink-0 gap-1.5 text-[10px] tabular-nums">{item.meta}</span>}
          {item.git && item.git !== "dirty" && <span aria-label={`Git: ${item.git}`} className={cn("shrink-0 text-[10px] font-medium", item.meta == null && "ml-auto", GIT_TONE[item.git])}>{GIT_MARK[item.git]}</span>}
          </>}
        </button>}
        {item.description && <span id={`${descriptionId}-${item.id}`} className="sr-only">{item.description}</span>}
        {!item.rename?.editing && <RowActions item={item} onCreate={() => { void startCreate(item.id, item.create!) }} />}
      </div>
      {renameError?.id === item.id && item.rename?.editing && <div style={{ marginLeft: paddingLeft + 20 }}>
        <ErrorText className="px-1 py-0.5">{renameError.message}</ErrorText>
      </div>}
      {item.detail && <div style={{ marginLeft: paddingLeft + 20 }}>{item.detail}</div>}
      <Collapse open={expanded} role="group" aria-label={`${item.label} contents`}>
        {item.sections?.length ? renderSections(item, item.sections, depth + 1, ancestors) : null}
        {renderContents(item, depth, ancestors, !item.sections?.length)}
      </Collapse>
    </motion.div>
  })

  /** The children of `item` at `depth + 1`, "Empty" when it has none unless `showEmpty` is off, its "Show more" and its create form. */
  const renderContents = (item: FileTreeItem<T>, depth: number, ancestors: ReadonlySet<string>, showEmpty = true): ReactNode => <>
    <AnimatePresence initial={false}>{renderItems(visibleChildren(item, uncappedIds.has(item.id)), depth + 1, new Set(ancestors).add(item.id))}</AnimatePresence>
    {showEmpty && item.children?.length === 0 && creation?.parentId !== item.id && <div
      style={{ marginLeft: INDENT_BASE + (depth + 1) * INDENT_STEP + 20 }} className={cn("flex items-center px-1 text-xs text-ink-faint", rowHeight(depth + 1))}>Empty</div>}
    <CapToggle item={item} depth={depth + 1} uncapped={uncappedIds.has(item.id)} onToggle={() => toggleCap(item.id)} />
    {creation?.parentId === item.id && <InlineCreateForm
      action={creation.action} depth={depth + 1}
      onDone={() => setCreation((current) => current === creation ? null : current)}
      onCancel={() => setCreation(null)}
    />}
  </>

  /** The section strip of `parent` at `depth`, then the open section's contents at the same depth. */
  const renderSections = (parent: FileTreeItem<T>, sections: FileTreeItem<T>[], depth: number, ancestors: ReadonlySet<string>): ReactNode => {
    const open = sections.find((section) => controller.isExpanded(section.id))
    /** Open `section` alone, or close it when it is the open one. */
    const choose = (section: FileTreeItem<T>) => {
      controller.set(Object.fromEntries(sections.map((other) => [other.id, other === section && !controller.isExpanded(section.id)])))
    }
    const onKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
      if (event.key === "Escape" && open) {
        event.stopPropagation()
        choose(open)
        return
      }
      if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return
      const buttons = [...event.currentTarget.querySelectorAll<HTMLElement>("[data-section]")]
      const at = buttons.indexOf(document.activeElement as HTMLElement)
      if (at < 0) return
      event.preventDefault()
      buttons[(at + (event.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length]?.focus()
    }
    return <div className={cn((parent.children?.length ?? 0) > 0 && "mb-2")}>
      <div role="toolbar" aria-label={`${parent.label} sections`} onKeyDown={onKeyDown}
        className={cn("group/row flex min-w-0 items-center gap-1 pr-1", rowHeight(depth))} style={{ marginLeft: INDENT_BASE + depth * INDENT_STEP - 4 }}>
        {sections.map((section) => {
          const Icon = section.icon ?? ChevronRight
          const isOpen = section === open
          return <button key={section.id} type="button" data-section aria-label={section.label} aria-pressed={isOpen}
            tabIndex={isOpen || (!open && section === sections[0]) ? 0 : -1}
            onClick={() => choose(section)}
            {...dropTarget(section)}
            className={cn("relative shrink-0 rounded-md p-1 transition-colors focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted motion-reduce:transition-none",
              isOpen ? "bg-surface-elevated text-ink" : section.children?.length === 0 ? "text-ink-faint/50 hover:text-ink" : "text-ink-faint hover:text-ink",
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
        {renderContents(open, depth - 1, new Set(ancestors).add(parent.id))}
      </div>}
    </div>
  }

  return <div aria-label={label} data-file-tree>
    {!hidesLabel && <div className="group/row flex h-7 items-center justify-between px-2 mb-1">
      <div className="flex items-center gap-1.5">
        {labelAction
          ? <button type="button" aria-label={labelAction.label} onClick={labelAction.onClick} className="rounded text-xs font-medium text-ink-subtle hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">{label}</button>
          : <span className="text-xs font-medium text-ink-subtle">{label}</span>}
      </div>
      <div className="flex items-center gap-0.5">
        {headerActions}
        {create && <div className={ACTIONS_CLASS}>
          <TreeActionButton icon={Plus} label={create.label} onClick={() => { void startCreate(null, create) }} />
        </div>}
      </div>
    </div>}
    {creation?.parentId === null && <InlineCreateForm action={creation.action} depth={0}
      onDone={() => setCreation((current) => current === creation ? null : current)} onCancel={() => setCreation(null)} />}
    {loading ? <div className="space-y-2 px-2 py-1"><Skeleton className="h-3 w-24" /><Skeleton className="h-3 w-32" /></div>
      : <div className="min-h-2"
        onDragOver={(event) => {
          if (event.target !== event.currentTarget || !onMoveToRoot || !carriesKind(event.dataTransfer.types)) return
          event.preventDefault()
          event.dataTransfer.dropEffect = "move"
        }}
        onDrop={(event) => { if (event.target === event.currentTarget) void handleDrop(event) }}
      ><AnimatePresence initial={false}>{renderItems(items, 0)}</AnimatePresence></div>}
    <ErrorText className="px-2 py-1">{actionError}</ErrorText>
  </div>
}

/** "Show N more" / "Show less" row under a branch with more children than its `childLimit`. */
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
  return <button type="button" onClick={onToggle} style={{ marginLeft: INDENT_BASE + depth * INDENT_STEP + 20 }}
    className="flex h-7 items-center rounded px-1 text-xs text-ink-faint hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
    {uncapped ? "Show less" : `Show ${hidden} more`}
  </button>
}

/** The hover actions of a row (in a div) or open section (in a span, without delete), then its create button. */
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
    {/* Creating is the row's main action, so it stays visible at the row end while the rest appears on hover. */}
    {item.create && <TreeActionButton icon={Plus} label={item.create.label} onClick={onCreate} />}
  </>
}

/** A row's "…" button and its menu of secondary actions, the destructive ones last and set apart. */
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
    // The menu closes on Escape by itself, focus goes back to its button.
    if (event.key === "Escape") trigger.current?.focus()
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return
    event.preventDefault()
    const items = [...(list.current?.querySelectorAll<HTMLElement>("[role=menuitem]") ?? [])]
    const at = items.indexOf(document.activeElement as HTMLElement)
    items[(at + (event.key === "ArrowDown" ? 1 : -1) + items.length) % items.length]?.focus()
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
  /** Open window: "choice" first when floating, then "then" for the `then` choice of the picked option, null once picked. */
  const [picking, setPicking] = useState<"choice" | "then" | null>(action.choice?.floating ? "choice" : null)
  const thenChoice = choice == null ? undefined : action.choice?.then?.[choice]
  const openChoice = picking === "choice" ? action.choice : picking === "then" ? thenChoice : undefined
  const nameInput = useRef<HTMLInputElement>(null)
  const { run, pending: saving, error } = useAsyncAction(async (chosen: string | undefined, subchosen: string | undefined) => {
    await action.onSubmit(name.trim(), chosen, subchosen)
    onDone()
  }, "Could not create this item")
  const submit = () => {
    if (!name.trim() || saving) return
    void run(choice, thenChoice ? subchoice : undefined)
  }
  /** Take the pick of the open window: the first choice opens the `then` choice of its option when there is one. */
  const confirmPick = (chosen: string) => {
    const next = picking === "choice" ? action.choice?.then?.[chosen] : undefined
    if (picking === "choice") {
      setChoice(chosen)
      setSubchoice(next?.initial)
    } else {
      setSubchoice(chosen)
    }
    setPicking(next ? "then" : null)
    // The window unmounts after this commit, then focus returns to the name.
    if (!next) requestAnimationFrame(() => nameInput.current?.focus())
  }
  return <div style={{ marginLeft: INDENT_BASE + depth * INDENT_STEP + 20 }}>
    <input ref={nameInput} autoFocus aria-label={action.placeholder} placeholder={action.placeholder} value={name} disabled={saving}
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
  // Window-level keys: the name field behind the window may hold focus, so the list cannot rely on having it.
  useEventListener("window", "keydown", (event) => {
    const backwards = event.key === "ArrowUp" || (event.key === "Tab" && event.shiftKey)
    const forwards = event.key === "ArrowDown" || (event.key === "Tab" && !event.shiftKey)
    if (event.key !== "Enter" && !backwards && !forwards) return
    event.preventDefault()
    event.stopPropagation()
    if (event.key === "Enter") onConfirm(selected)
    else setSelected(choice.options[(choice.options.indexOf(selected) + (backwards ? -1 : 1) + choice.options.length) % choice.options.length])
  }, { capture: true })
  // Portaled: inside the sidebar the fixed backdrop is contained by it and the panel is squeezed to no width.
  return createPortal(<FloatingWindow label={choice.label} onClose={onCancel} panelClassName="h-auto w-60 max-w-full rounded-2xl p-2">
    <div role="listbox" aria-label={choice.label} className="flex flex-col">
      {choice.options.map((option) => <div key={option} role="option" aria-selected={option === selected}
        onClick={() => onConfirm(option)}
        className={cn("cursor-pointer rounded-lg px-3 py-1.5 text-sm text-ink-muted", option === selected && "bg-hover text-ink")}>
        {option}
      </div>)}
    </div>
  </FloatingWindow>, document.body)
}

/** A row's label while it is renamed: Enter saves, leaving saves a changed name, Escape keeps the old one. */
function RenameInput({ label, rename, onError }: { label: string; rename: InlineRename; onError: (message: string) => void }) {
  const [name, setName] = useState(label)
  const [saving, setSaving] = useState(false)
  // Leaving after a refused name drops it instead of asking again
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

  // Read-only rather than disabled while saving, so a refused name keeps the focus for another try
  return <input ref={input} aria-label={`Rename ${label}`} value={name} readOnly={saving} aria-busy={saving}
    onChange={(event) => setName(event.target.value)}
    onKeyDown={(event) => {
      if (event.key !== "Enter") return
      event.preventDefault()
      void save(false)
    }}
    onBlur={() => { void save(true) }}
    className="h-5 min-w-0 flex-1 rounded bg-surface-elevated px-1 text-xs text-ink outline-none ring-1 ring-ink-muted/40 transition-[box-shadow,opacity] focus:ring-ink-muted/70 aria-busy:opacity-60 motion-reduce:transition-none"
  />
}
