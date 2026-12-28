// Floating editor of prompt files: edit, reorder, create and delete, with `{{block}}` insertion.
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

interface PromptEditorProps {
  open: boolean
  onClose: () => void
}

const MAX_SLUG_LENGTH = 64

function slugify(s: string): string {
  return s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, MAX_SLUG_LENGTH) || "prompt"
}

export function PromptEditor({ open, onClose }: PromptEditorProps) {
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

  const saveOrder = () => {
    draggedSlug.current = null
    void savePromptOrder(prompts.map(p => p.slug))
  }

  const reloadLists = useCallback(() => Promise.all([fetchPromptList(), fetchPromptBlocks()]).then(([list, blockTexts]) => {
    setPrompts(list)
    setBlocks(blockTexts)
  }), [])

  /** Also hands the saved prompts to every tab. */
  const reloadAfterChange = useCallback(async () => {
    const [, resolved] = await Promise.all([reloadLists(), fetchPrompts()])
    promptsResource.set(resolved)
  }, [reloadLists])

  useEffect(() => {
    if (open) void reloadLists()
  }, [open, reloadLists])

  const load = useCallback(async (slug: string) => {
    const { content: raw } = await fetchPromptRaw(slug)
    setSelected(slug)
    setContent(raw)
    setDirty(false)
    setCreating(false)
  }, [])

  const handleSave = useCallback(async () => {
    if (!selected) return
    await savePrompt(selected, content)
    setDirty(false)
    await reloadAfterChange()
  }, [selected, content, reloadAfterChange])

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
  }, [selected, prompts, schedule, reloadAfterChange])

  const { run: create, pending: savingNew, error: createError, setError: setCreateError } = useAsyncAction(async () => {
    const slug = slugify(newName)
    const initial = `---\nname: ${newName.trim()}\nincludes:\n---\n\n`
    await createPrompt(slug, initial)
    setCreating(false)
    setNewName("")
    await reloadAfterChange()
    await load(slug)
  }, "Could not create the prompt")

  const handleCreate = () => {
    if (newName.trim() && !savingNew) void create()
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

  if (!open) return null

  const selectedName = selected ? prompts.find(p => p.slug === selected)?.name ?? selected : undefined
  return (
    <FloatingWindow
      onClose={onClose}
      title="Prompts"
      icon={BookOpen}
      page={selectedName && dirty ? `${selectedName} (unsaved)` : selectedName}
      actions={<>
        <IconButton icon={Plus} label="Create prompt" onClick={startCreating} />
        <IconButton icon={RefreshCw} label="Refresh prompts" onClick={() => void reloadLists()} />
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
              <ErrorText className="w-full">{createError}</ErrorText>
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
                onClick={() => load(p.slug)}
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
    </FloatingWindow>
  )
}
