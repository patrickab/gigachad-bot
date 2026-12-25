// The phone's model picker: the current model as a button of the composer row, opening a searchable sheet of the models
// grouped as the caller lists them, with the thinking levels of the current model on top where it has any.
// - Values are opaque to it: `ThreadModelPicker` and `ChatModelPicker` bring their catalogs and read the pick back
"use client"

import { useEffect, useRef, useState } from "react"
import { Check, ChevronDown, Search } from "lucide-react"
import { BottomSheet, EmptyNote, SectionHeading, Segments, SheetRow } from "./ui"

export interface ModelGroup {
  label: string
  models: { value: string; label: string }[]
}

interface ModelSheetProps {
  groups: readonly ModelGroup[]
  value: string
  /** The current model's name, also when no group lists it. */
  label: string
  disabled?: boolean
  onChange: (value: string) => void
  thinking?: { levels: readonly string[]; value: string; onChange: (level: string) => void }
}

export function ModelSheet({ groups, value, label, disabled, onChange, thinking }: ModelSheetProps) {
  const [isOpen, setOpen] = useState(false)
  return <>
    <button type="button" aria-label={`Model: ${label}`} aria-haspopup="dialog" disabled={disabled} onClick={() => setOpen(true)}
      className="flex min-h-11 min-w-0 items-center gap-1 rounded-full px-2.5 text-sm text-ink-muted active:bg-hover disabled:opacity-40">
      <span className="truncate">{label}</span>
      {thinking && <span className="shrink-0 text-ink-faint">{thinking.value}</span>}
      <ChevronDown className="h-3.5 w-3.5 shrink-0 text-ink-faint" aria-hidden="true" />
    </button>
    <BottomSheet title="Model" isOpen={isOpen} onClose={() => setOpen(false)}>
      <ModelChoices groups={groups} value={value} thinking={thinking} onPick={(picked) => { setOpen(false); if (picked !== value) onChange(picked) }} />
    </BottomSheet>
  </>
}

function ModelChoices({ groups, value, thinking, onPick }: Pick<ModelSheetProps, "groups" | "value" | "thinking"> & { onPick: (value: string) => void }) {
  const [query, setQuery] = useState("")
  const listRef = useRef<HTMLDivElement>(null)
  useEffect(() => { listRef.current?.querySelector("[aria-pressed=true]")?.scrollIntoView?.({ block: "center" }) }, [])
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  const shown = groups
    .map((group) => ({ ...group, models: group.models.filter((model) => words.every((word) => `${group.label} ${model.label}`.toLowerCase().includes(word))) }))
    .filter((group) => group.models.length > 0)
  return <>
    <div className="sticky top-0 z-10 bg-surface pb-1">
      <label className="mx-1 flex items-center gap-2 rounded-full border border-divider bg-paper px-4">
        <Search className="h-4 w-4 shrink-0 text-ink-faint" aria-hidden="true" />
        <input type="search" aria-label="Search models" placeholder="Search models" value={query} onChange={(event) => setQuery(event.target.value)}
          spellCheck={false} autoCapitalize="off" className="min-h-11 min-w-0 flex-1 bg-transparent text-base text-ink outline-none [&::-webkit-search-cancel-button]:hidden placeholder:text-ink-faint" />
      </label>
      {thinking && <Segments label="Thinking" value={thinking.value} onChange={thinking.onChange} options={thinking.levels.map((level) => ({ value: level, label: level }))} />}
    </div>
    <div ref={listRef}>
      {shown.map((group) => (
        <section key={group.label} aria-label={group.label}>
          <SectionHeading>{group.label}</SectionHeading>
          {group.models.map((model) => (
            <SheetRow key={model.value} label={model.label} selected={model.value === value} onClick={() => onPick(model.value)}
              trailing={model.value === value && <Check className="h-4 w-4 shrink-0" aria-hidden="true" />} />
          ))}
        </section>
      ))}
      {shown.length === 0 && <EmptyNote>{words.length > 0 ? "No matches" : "No model is available"}</EmptyNote>}
    </div>
  </>
}
