// The Connectors tab's control beside the search field: installs an MCP server by its address.
// - What was typed and a running install outlive the closed popover, so a press outside it loses nothing
"use client"

import { useState, type FormEvent } from "react"
import { Plus } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { describeError } from "@/lib/utils"
import { addConnector } from "./libraryItems"
import { StoreButton } from "./StoreDetail"

const INPUT_CLASS = "w-full rounded-lg border border-divider bg-surface/60 px-2.5 py-2 text-xs text-ink outline-none transition-colors placeholder:text-ink-subtle focus:border-ink-muted"

export function AddConnector({ onChanged }: { onChanged: () => void }) {
  const popover = usePillPopover()
  const [address, setAddress] = useState("")
  const [name, setName] = useState("")
  const [isAdding, setIsAdding] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const url = address.trim()
  const hasQueryString = url.includes("?")
  const add = async (event: FormEvent) => {
    event.preventDefault()
    if (isAdding || url === "") return
    setIsAdding(true)
    setError(null)
    try {
      await addConnector(url, name.trim() || undefined)
      setAddress("")
      setName("")
      popover.close()
      onChanged()
    } catch (cause) {
      setError(describeError(cause))
    } finally {
      setIsAdding(false)
    }
  }

  return (
    <PillPopover
      popover={popover}
      label="Add a connector by its address"
      triggerLabel="Add by address"
      triggerContent={<><Plus className="h-3.5 w-3.5 shrink-0" aria-hidden="true" /><span className="whitespace-nowrap">Add by address</span></>}
      triggerClassName="h-8.5 rounded-lg focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
      placement="below"
      align="end"
      panelClassName="w-80"
    >
      <form onSubmit={(event) => void add(event)} className="flex flex-col gap-2 p-3">
        <input autoFocus value={address} onChange={(event) => setAddress(event.target.value)} disabled={isAdding} aria-label="Address" placeholder="https://…" inputMode="url" spellCheck={false} autoComplete="off" className={INPUT_CLASS} />
        <input value={name} onChange={(event) => setName(event.target.value)} disabled={isAdding} aria-label="Name (optional)" placeholder="Name (optional)" spellCheck={false} autoComplete="off" className={INPUT_CLASS} />
        {hasQueryString && <p role="status" className="text-[11px] text-ink-muted">The part after the question mark is stored in plain text: leave out a key.</p>}
        <ErrorText className="break-words">{error}</ErrorText>
        <div className="flex justify-end">
          <StoreButton primary type="submit" disabled={isAdding || url === ""}>{isAdding ? "Adding…" : "Add"}</StoreButton>
        </div>
      </form>
    </PillPopover>
  )
}
