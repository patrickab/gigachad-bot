// Floating editor of prompt files: edit, reorder, create and delete, with `{{block}}` insertion.
// Leaving a changed prompt saves it first. Shows why a read or a change failed: a refused save keeps
// the window and the text, a refused order is taken back.
"use client"

import { useState, useEffect, useCallback, useRef } from "react"
import { BookOpen, Plus, Trash2, Save, RefreshCw } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { IconButton } from "@/components/ui/IconButton"
import { cn, isModKey } from "@/lib/utils"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import {
  fetchPromptList, fetchPromptBlocks, fetchPromptRaw, createPrompt, savePrompt, deletePrompt, savePromptOrder, fetchPrompts,
  promptsResource,
} from "@/lib/client"
import type { PromptMeta } from "@/lib/domain/types"

const MAX_SLUG_LENGTH = 64

function slugify(s: string): string {
  return s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, MAX_SLUG_LENGTH) || "prompt"
}

const perform: (action: () => Promise<unknown>, failure: string) => Promise<unknown> = (action) => action()
const failureText = (_action: () => Promise<unknown>, failure: string) => failure

interface OpenPrompt {
  slug: string | null
  content: string
  /** The content as the backend holds it. */
  savedContent: string
}

const NO_PROMPT: OpenPrompt = { slug: null, content: "", savedContent: "" }

const hasUnsavedText = ({ content, savedContent }: OpenPrompt) => content !== savedContent

export function PromptEditor({ onClose }: { onClose: () => void }) {
  const { schedule, pending } = useUndoDelete()
  const [prompts, setPrompts] = useState<PromptMeta[]>([])
  const [blocks, setBlocks] = useState<Record<string, string>>({})
  const [openText, setOpenText] = useState(NO_PROMPT)
  /** `openText` for code that resumes after a save or a read, where the rendered value is out of date. */
  const latestOpenText = useRef(NO_PROMPT)
  const changeOpenText = useCallback((change: Partial<OpenPrompt>) => {
    latestOpenText.current = { ...latestOpenText.current, ...change }
    setOpenText(latestOpenText.current)
  }, [])
  const { slug: selected, content } = openText
  const isDirty = hasUnsavedText(openText)
  const [creating, setCreating] = useState(false)
  const [newName, setNewName] = useState("")
  useEscapeLayer(() => setCreating(false), creating)
  const draggedSlug = useRef<string | null>(null)
  /** The list as the backend holds it, which a refused order goes back to. */
  const storedPrompts = useRef<PromptMeta[]>([])
  const [isSaving, setIsSaving] = useState(false)
  /** Resolves false when the running save is refused, null while none runs. */
  const runningSave = useRef<Promise<boolean> | null>(null)
  /** Runs a read or a change. All share one error text, which the next run replaces. */
  const { run: attempt, error, setError } = useAsyncAction(perform, failureText)

  const moveDraggedTo = (overSlug: string) => {
    const slug = draggedSlug.current
    if (!slug || slug === overSlug) return
    setPrompts((current) => {
      const from = current.findIndex(p => p.slug === slug)
      const to = current.findIndex(p => p.slug === overSlug)
      if (from < 0 || to < 0) return current
      const next = [...current]
      next.splice(to, 0, next.splice(from, 1)[0])
      return next
    })
  }

  const reloadLists = useCallback(() => Promise.all([fetchPromptList(), fetchPromptBlocks()]).then(([list, blockTexts]) => {
    storedPrompts.current = list
    setPrompts(list)
    setBlocks(blockTexts)
  }), [])

  /** Also hands the saved prompts to every tab. */
  const reloadAfterChange = useCallback(async () => {
    const [, resolved] = await Promise.all([reloadLists(), fetchPrompts()])
    promptsResource.set(resolved)
  }, [reloadLists])

  const refresh = useCallback(() => attempt(reloadLists, "Could not load the prompts"), [attempt, reloadLists])

  useEffect(() => { void refresh() }, [refresh])

  const saveOrder = async () => {
    draggedSlug.current = null
    const isStored = await attempt(() => savePromptOrder(prompts.map(p => p.slug)), "Could not store the new order")
    if (isStored) storedPrompts.current = prompts
    else setPrompts(storedPrompts.current)
  }

  /** Resolves false when the save is refused. */
  const saveText = async () => {
    const { slug, content: sentContent } = latestOpenText.current
    if (!slug) return true
    const save = attempt(async () => {
      await savePrompt(slug, sentContent)
      if (latestOpenText.current.slug === slug) changeOpenText({ savedContent: sentContent })
    }, "Could not save the prompt")
    runningSave.current = save
    setIsSaving(true)
    const isSaved = await save
    if (runningSave.current === save) {
      runningSave.current = null
      setIsSaving(false)
    }
    // Not awaited: leaving the text needs no fresh lists
    if (isSaved) void attempt(reloadAfterChange, "Could not load the prompts")
    return isSaved
  }

  /** Saves until nothing is unsaved. False when a save was refused: the text stays, for the user to read why. */
  const mayLeaveText = async () => {
    while (runningSave.current || hasUnsavedText(latestOpenText.current)) {
      if (!await (runningSave.current ?? saveText())) return false
    }
    return true
  }

  const close = async () => {
    if (await mayLeaveText()) onClose()
  }

  const openPrompt = async (slug: string) => {
    if (!await mayLeaveText()) return
    await attempt(async () => {
      const { content: raw } = await fetchPromptRaw(slug)
      // Text typed during the read is not replaced: the next leave saves it
      if (hasUnsavedText(latestOpenText.current)) return
      changeOpenText({ slug, content: raw, savedContent: raw })
      setCreating(false)
    }, "Could not open the prompt")
  }

  const handleDelete = useCallback(() => {
    if (!selected) return
    const slug = selected
    schedule(`prompt:${slug}`, prompts.find((prompt) => prompt.slug === slug)?.name ?? slug, async () => {
      await deletePrompt(slug)
      await reloadAfterChange()
    })
    changeOpenText(NO_PROMPT)
    setError("")
  }, [selected, prompts, schedule, reloadAfterChange, changeOpenText, setError])

  const { run: create, pending: savingNew, error: createError, setError: setCreateError } = useAsyncAction(async (slug: string) => {
    const initial = `---\nname: ${newName.trim()}\nincludes:\n---\n\n`
    await createPrompt(slug, initial)
    setCreating(false)
    setNewName("")
  }, "Could not create the prompt")

  const handleCreate = async () => {
    if (!newName.trim() || savingNew) return
    const slug = slugify(newName)
    if (!await create(slug)) return
    const isListCurrent = await attempt(reloadAfterChange, "Could not load the prompts")
    if (isListCurrent) await openPrompt(slug)
  }

  const startCreating = () => {
    setCreating(true)
    setNewName("")
    setCreateError("")
  }

  const insertBlock = useCallback((blockName: string) => {
    changeOpenText({ content: `${latestOpenText.current.content}\n{{${blockName}}}` })
  }, [changeOpenText])

  const selectedName = selected ? prompts.find(p => p.slug === selected)?.name ?? selected : undefined
  // Tells why the window stays when it is closed during a save, which takes long while the backend is out of reach
  const saveState = isSaving ? "saving" : "unsaved"
  return (
    <FloatingWindow
      onClose={close}
      title="Prompts"
      icon={BookOpen}
      page={selectedName && isDirty ? `${selectedName} (${saveState})` : selectedName}
      actions={<>
        <IconButton icon={Plus} label="Create prompt" onClick={startCreating} />
        <IconButton icon={RefreshCw} label="Refresh prompts" onClick={refresh} />
        {selected && (
          <>
            <button
              onClick={saveText}
              disabled={!isDirty}
              className="button-primary flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs transition-colors disabled:opacity-40"
            >
              <Save className="h-3.5 w-3.5" /> Save
            </button>
            <button onClick={handleDelete} className="flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs text-danger hover:bg-danger-soft transition-colors">
              <Trash2 className="h-3.5 w-3.5" /> Delete
            </button>
          </>
        )}
      </>}
    >
      <div className="flex min-h-0 flex-1">
        <div className="w-56 shrink-0 border-r border-divider/50 flex flex-col">
          {creating && (
            <div className="p-2 border-b border-divider/50 flex flex-wrap gap-1">
              <input
                autoFocus
                value={newName}
                onChange={e => setNewName(e.target.value)}
                onKeyDown={e => { if (e.key === "Enter") handleCreate() }}
                placeholder="Prompt name..."
                className="min-w-0 flex-1 rounded border border-divider px-2 py-1 text-xs text-ink outline-none"
              />
              <button aria-label="Save new prompt" onClick={handleCreate} className="p-1 rounded hover:bg-hover text-ink-muted hover:text-ink">
                <Save className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          <div className="flex-1 overflow-y-auto">
            {prompts.filter((prompt) => !pending(`prompt:${prompt.slug}`)).map(p => (
              <button
                key={p.slug}
                draggable
                onDragStart={() => { draggedSlug.current = p.slug }}
                onDragEnter={() => moveDraggedTo(p.slug)}
                onDragOver={e => e.preventDefault()}
                onDragEnd={saveOrder}
                onClick={() => openPrompt(p.slug)}
                className={cn(
                  "w-full text-left px-3 py-2 text-xs transition-colors truncate cursor-grab active:cursor-grabbing",
                  selected === p.slug ? "bg-surface text-ink" : "text-ink-muted hover:bg-hover hover:text-ink"
                )}
              >
                {p.name}
              </button>
            ))}
          </div>
        </div>

        <div className="flex-1 flex flex-col min-w-0">
          {selected ? (
            <div className="flex-1 flex min-h-0">
              <textarea
                value={content}
                onChange={e => changeOpenText({ content: e.target.value })}
                onKeyDown={e => { if (isModKey(e) && e.key === "s") { e.preventDefault(); saveText() } }}
                spellCheck={false}
                className="flex-1 resize-none bg-transparent p-4 text-xs text-ink font-mono outline-none leading-relaxed"
                placeholder="Write your prompt..."
              />

              <div className="w-44 shrink-0 border-l border-divider/50 flex flex-col">
                <div className="p-2 border-b border-divider/50">
                  <span className="text-[10px] font-medium text-ink-subtle uppercase tracking-wide">Blocks</span>
                </div>
                <div className="flex-1 overflow-y-auto p-1">
                  {Object.keys(blocks).map(name => (
                    <button
                      key={name}
                      onClick={() => insertBlock(name)}
                      className="w-full text-left px-2 py-1.5 text-xs text-ink-muted hover:text-ink hover:bg-hover rounded transition-colors truncate"
                    >
                      {`{{${name}}}`}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="flex-1 flex items-center justify-center text-ink-faint text-sm">
              Select a prompt to edit, or create a new one
            </div>
          )}
        </div>
      </div>
      {/* Below the content, so its appearing moves neither the list nor the text */}
      <ErrorText className="shrink-0 border-t border-divider/50 px-4 py-2">{(creating && createError) || error}</ErrorText>
    </FloatingWindow>
  )
}
