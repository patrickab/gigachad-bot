// A project's kanban board: cards drag between columns, click to advance, right-click to go back.
// A refused move puts the card back and shows the reason until a move started after it succeeds.
// A project that cannot be loaded shows the reason with a retry in the board's window.
"use client"

import { useCallback, useState, useRef } from "react"
import { motion } from "framer-motion"
import { LayoutDashboard, Plus, X } from "lucide-react"
import { cn, errorMessage } from "@/lib/utils"
import { loadProject, addProjectCard, moveProjectCard, deleteProjectCard } from "@/lib/client"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useResetOnOpen } from "@/hooks/useResetOnChange"
import { useLoadWhile } from "@/hooks/useLoadWhile"
import type { KanbanColumnId, ProjectData } from "@/lib/domain/projects"
import { ElevationProvider, ElevatedContainer } from "@/components/ui/ElevatedContainer"
import { BoardColumn } from "@/components/ui/BoardColumn"
import { LoadFailure, LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ErrorText } from "@/components/ui/ErrorText"
import { FloatingWindow } from "@/components/ui/FloatingWindow"

const COLUMNS: { id: KanbanColumnId; label: string }[] = [
  { id: "backlog", label: "Backlog" },
  { id: "doing", label: "Doing" },
  { id: "done", label: "Done" },
]

const NEXT_STATE: Record<KanbanColumnId, KanbanColumnId> = {
  backlog: "doing",
  doing: "done",
  done: "backlog",
}

const PREV_STATE: Record<KanbanColumnId, KanbanColumnId> = {
  backlog: "done",
  doing: "backlog",
  done: "doing",
}

const INPUT_CLASS = cn(
  "w-full rounded-lg border border-divider-strong px-3 py-2.5 text-sm text-ink placeholder-ink-faint",
  "outline-none transition-all focus:border-divider-strong"
)

const emptyCounters = () => ({ backlog: 0, doing: 0, done: 0 })

type Card = ProjectData["kanban"][number]

const patchCard = (data: ProjectData | null, cardId: string, next: (card: Card) => Card): ProjectData | null =>
  data ? { ...data, kanban: data.kanban.map((card) => card.id === cardId ? next(card) : card) } : data

interface AddCardModalProps {
  open: boolean
  onClose: () => void
  onAdd: (title: string, description: string, state: KanbanColumnId) => Promise<void>
  defaultState: KanbanColumnId
}

/** A failed add keeps the dialog open with its text. */
function AddCardModal({ open, onClose, onAdd, defaultState }: AddCardModalProps) {
  const [title, setTitle] = useState("")
  const [desc, setDesc] = useState("")

  const { run: submit, pending: saving, error, setError } = useAsyncAction(async () => {
    await onAdd(title.trim(), desc.trim(), defaultState)
    onClose()
  }, "Could not add the card")

  useResetOnOpen(open, () => {
    setTitle("")
    setDesc("")
    setError("")
  })

  const handleKeyDown = (e: React.KeyboardEvent<HTMLFormElement>) => {
    if (e.key === "Enter") {
      e.preventDefault()
      if (title.trim() && !saving) void submit()
    }
  }

  return (
    <FloatingWindow open={open} variant="dialog" onClose={onClose} icon={Plus} title="Add card" page={defaultState}>
      <form onKeyDown={handleKeyDown} className="space-y-3">
        <input
          autoFocus
          type="text"
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          className={INPUT_CLASS}
          placeholder="Title"
          required
          autoComplete="off"
          spellCheck={false}
        />
        <input
          type="text"
          value={desc}
          onChange={(e) => setDesc(e.target.value)}
          className={INPUT_CLASS}
          placeholder="Description (optional)"
          autoComplete="off"
          spellCheck={false}
        />
        <ErrorText>{error}</ErrorText>
      </form>
    </FloatingWindow>
  )
}

/** Remount per `slug` (via `key`), so a late response never lands on another project. */
function useProjectBoard(slug: string) {
  const [projectData, setProjectData] = useState<ProjectData | null>(null)
  const [isLoading, setIsLoading] = useState(true)
  const [loadError, setLoadError] = useState("")
  const [moveError, setMoveError] = useState("")
  const refusedMoveCount = useRef(0)

  const load = useCallback(() => loadProject(slug), [slug])
  useLoadWhile(isLoading, load, (project) => {
    setProjectData(project)
    setIsLoading(false)
  }, (cause) => {
    setLoadError(errorMessage(cause, "Could not load the project"))
    setIsLoading(false)
  })
  const retryLoad = () => setIsLoading(true)

  const addCard = useCallback(async (title: string, description: string, state: KanbanColumnId) => {
    const card = await addProjectCard(slug, title, description, state)
    setProjectData((prev) => prev ? { ...prev, kanban: [...prev.kanban, card] } : prev)
  }, [slug])

  const moveCard = useCallback(async (cardId: string, state: KanbanColumnId) => {
    const original = projectData?.kanban.find((c) => c.id === cardId)
    const refusedMovesAtStart = refusedMoveCount.current
    setProjectData((prev) => patchCard(prev, cardId, (card) => ({ ...card, state })))
    try {
      const updated = await moveProjectCard(slug, cardId, state)
      setProjectData((prev) => patchCard(prev, cardId, () => updated))
      // A move refused while this one ran stays told: the user may not have read it yet
      if (refusedMoveCount.current === refusedMovesAtStart) setMoveError("")
    } catch (cause) {
      refusedMoveCount.current += 1
      if (original) setProjectData((prev) => patchCard(prev, cardId, () => original))
      setMoveError(errorMessage(cause, "Could not move the card"))
    }
  }, [slug, projectData])

  const deleteCard = useCallback(async (cardId: string) => {
    await deleteProjectCard(slug, cardId)
    setProjectData((prev) => prev ? { ...prev, kanban: prev.kanban.filter((c) => c.id !== cardId) } : prev)
  }, [slug])

  return { projectData, isLoading, loadError, retryLoad, addCard, moveCard, moveError, deleteCard }
}

export function ProjectDashboard({ slug, onClose }: { slug: string; onClose: () => void }) {
  const { projectData, isLoading, loadError, retryLoad, addCard, moveCard, moveError, deleteCard } = useProjectBoard(slug)
  const { schedule, pending } = useUndoDelete()
  const [addModalState, setAddModalState] = useState<KanbanColumnId | null>(null)
  const [draggedCardId, setDraggedCardId] = useState<string | null>(null)
  const [dragOverCol, setDragOverCol] = useState<KanbanColumnId | null>(null)
  // Counted per column: entering a child element fires dragleave on the column
  const dragCounters = useRef<Record<string, number>>(emptyCounters())

  if (!projectData) {
    return (
      <>
        {/* The key of the loaded board's window: the project fills this window instead of opening another */}
        <FloatingWindow key="board" onClose={onClose} title={`${slug} Dashboard`} icon={LayoutDashboard}>
          <div className="flex flex-1 items-center justify-center">
            {isLoading ? <LoadingPlaceholder /> : <LoadFailure message={loadError} onRetry={retryLoad} />}
          </div>
        </FloatingWindow>
      </>
    )
  }

  const cardsByColumn = (col: KanbanColumnId) =>
    projectData.kanban.filter((card) => card.state === col && !pending(`card:${slug}:${card.id}`))

  return (
    <>
      <AddCardModal
        open={addModalState !== null}
        onClose={() => setAddModalState(null)}
        onAdd={addCard}
        defaultState={addModalState ?? "backlog"}
      />

      <FloatingWindow key="board" onClose={onClose} title={`${projectData.name || slug} Dashboard`} icon={LayoutDashboard}>
        <ElevationProvider base={1}>
          <div className="flex-1 p-10 pt-8 flex gap-6 overflow-hidden">
            {COLUMNS.map((col) => {
              const cards = cardsByColumn(col.id)
              const isOver = dragOverCol === col.id

              return (
                <BoardColumn
                  key={col.id}
                  title={col.label}
                  count={cards.length}
                  className={cn("min-w-0 transition-all", isOver ? "border-divider-strong" : "border-divider/40")}
                  action={
                    <button aria-label={`Add card to ${col.label}`}
                      onClick={() => setAddModalState(col.id)}
                      className="p-1 rounded-md text-ink-subtle hover:text-ink hover:bg-hover transition-all"
                    >
                      <Plus className="h-4 w-4" />
                    </button>
                  }
                  bodyProps={{
                    onDragOver: (e) => { e.preventDefault() },
                    onDragEnter: (e) => {
                      e.preventDefault()
                      dragCounters.current[col.id] = (dragCounters.current[col.id] ?? 0) + 1
                      setDragOverCol(col.id)
                    },
                    onDragLeave: () => {
                      dragCounters.current[col.id] = Math.max(0, (dragCounters.current[col.id] ?? 1) - 1)
                      if (dragCounters.current[col.id] === 0) setDragOverCol(null)
                    },
                    onDrop: (e) => {
                      const cardId = e.dataTransfer.getData("text/plain")
                      dragCounters.current[col.id] = 0
                      setDragOverCol(null)
                      setDraggedCardId(null)
                      if (cardId) moveCard(cardId, col.id)
                    },
                    className: "flex-1 space-y-2.5 transition-all",
                  }}
                  footer={
                    isOver && draggedCardId && (
                      <div className="w-full p-4 rounded-xl border border-dashed border-divider bg-overlay/60 h-16" />
                    )
                  }
                >
                  {cards.map((card) => (
                    <motion.div
                      key={card.id}
                      layout
                      initial={{ opacity: 0, scale: 0.95 }}
                      animate={{
                        opacity: draggedCardId === card.id ? 0 : 1,
                        scale: 1
                      }}
                      exit={{ opacity: 0, scale: 0.95 }}
                      transition={{ duration: 0.2 }}
                    >
                      <ElevatedContainer
                        draggable
                        onDragStart={(e) => {
                          e.dataTransfer.setData("text/plain", card.id)
                          // Defer so the drag image is captured before the original fades out
                          setTimeout(() => setDraggedCardId(card.id), 0)
                        }}
                        onDragEnd={() => {
                          dragCounters.current = emptyCounters()
                          setDraggedCardId(null)
                          setDragOverCol(null)
                        }}
                        onClick={() => moveCard(card.id, NEXT_STATE[col.id])}
                        onContextMenu={(e) => {
                          e.preventDefault()
                          moveCard(card.id, PREV_STATE[col.id])
                        }}
                        hoverLift
                        className="group relative w-full rounded-xl border border-divider/40 overflow-hidden cursor-grab active:cursor-grabbing select-none transition-all shadow-[var(--shadow-md)]"
                      >
                        <div className="p-4 flex flex-col gap-1 pr-6 [@media(hover:none)]:pr-10">
                          <span className="text-sm font-semibold text-ink">
                            {card.title}
                          </span>
                          {card.description && (
                            <span className="text-xs text-ink-muted leading-relaxed mt-1 line-clamp-2">
                              {card.description}
                            </span>
                          )}
                        </div>

                        <button
                          aria-label={`Delete ${card.title}`}
                          onClick={(event) => {
                            event.stopPropagation()
                            schedule(`card:${slug}:${card.id}`, card.title, () => deleteCard(card.id))
                          }}
                          className="absolute top-3 right-3 shrink-0 hidden-until-hover group-hover:opacity-100 p-1.5 rounded-lg hover:bg-danger-soft text-ink-faint hover:text-danger transition-all"
                        >
                          <X className="h-3.5 w-3.5" />
                        </button>
                      </ElevatedContainer>
                    </motion.div>
                  ))}
                </BoardColumn>
              )
            })}
          </div>
          {/* Below the columns, so its appearing moves no card */}
          <ErrorText className="shrink-0 px-10 pb-4">{moveError}</ErrorText>
        </ElevationProvider>
      </FloatingWindow>
    </>
  )
}
