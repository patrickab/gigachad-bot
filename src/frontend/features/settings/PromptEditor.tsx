// Floating editor of prompt files: edit, reorder, create and delete, with `{{block}}` insertion.
// Shows why a read or a change failed: a refused save keeps the text, a refused order is taken back.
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

export function PromptEditor({ onClose }: { onClose: () => void }) {
  const { schedule, pending } = useUndoDelete()
  const [prompts, setPrompts] = useState<PromptMeta[]>([])
  const [blocks, setBlocks] = useState<Record<string, string>>({})
  const [selected, setSelected] = useState<string | null>(null)
  const [content, setContent] = useState("")
  const [dirty, setDirty] = useState(false)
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

  /** Waits for a running save. False when it was refused: the text stays, for the user to read why. */
  const mayLeaveText = async () => await runningSave.current !== false

  const close = async () => {
    if (await mayLeaveText()) onClose()
  }

  const openPrompt = async (slug: string) => {
    if (!await mayLeaveText()) return
    await attempt(async () => {
      const { content: raw } = await fetchPromptRaw(slug)
      setSelected(slug)
      setContent(raw)
      setDirty(false)
      setCreating(false)
    }, "Could not open the prompt")
  }

  const handleSave = async () => {
    if (!selected) return
    const save = attempt(async () => {
      await savePrompt(selected, content)
      setDirty(false)
    }, "Could not save the prompt")
    runningSave.current = save
    setIsSaving(true)
    const isSaved = await save
    if (runningSave.current === save) {
      runningSave.current = null
      setIsSaving(false)
    }
    if (isSaved) await attempt(reloadAfterChange, "Could not load the prompts")
  }

  const handleDelete = useCallback(() => {
    if (!selected) return
    const slug = selected
    schedule(`prompt:${slug}`, prompts.find((prompt) => prompt.slug === slug)?.name ?? slug, async () => {
      await deletePrompt(slug)
      await reloadAfterChange()
    })
    setSelected(null)
    setContent("")
    setDirty(false)
    setError("")
  }, [selected, prompts, schedule, reloadAfterChange, setError])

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
    setContent(prev => prev + `\n{{${blockName}}}`)
    setDirty(true)
  }, [])

  const selectedName = selected ? prompts.find(p => p.slug === selected)?.name ?? selected : undefined
  // Tells why the window stays when it is closed during a save, which takes long while the backend is out of reach
  const saveState = isSaving ? "saving" : "unsaved"
  return (
    <FloatingWindow
      onClose={close}
      title="Prompts"
      icon={BookOpen}
      page={selectedName && dirty ? `${selectedName} (${saveState})` : selectedName}
      actions={<>
        <IconButton icon={Plus} label="Create prompt" onClick={startCreating} />
        <IconButton icon={RefreshCw} label="Refresh prompts" onClick={refresh} />
        {selected && (
          <>
            <button
              onClick={handleSave}
              disabled={!dirty}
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
                onChange={e => { setContent(e.target.value); setDirty(true) }}
                onKeyDown={e => { if (isModKey(e) && e.key === "s") { e.preventDefault(); handleSave() } }}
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
