// The Connectors tab's control beside the search field: installs an MCP server by its address.
"use client"

import { useState, type FormEvent } from "react"
import { Plus } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { addConnector } from "./libraryItems"
import { StoreButton } from "./StoreDetail"

const INPUT_CLASS = "w-full rounded-lg border border-divider bg-surface/60 px-2.5 py-2 text-xs text-ink outline-none transition-colors placeholder:text-ink-subtle focus:border-divider-strong"

export function AddConnector({ onChanged }: { onChanged: () => void }) {
  const popover = usePillPopover()
  // Held here, not in the popover: a press outside closes it and must lose neither input nor a running install
  const [address, setAddress] = useState("")
  const [name, setName] = useState("")

  const url = address.trim()
  const hasQueryString = url.includes("?")
  const { run: add, pending: isAdding, error } = useAsyncAction(async () => {
    await addConnector(url, name.trim() || undefined)
    setAddress("")
    setName("")
    popover.close()
    onChanged()
  }, "Could not add the connector")
  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (!isAdding && url !== "") void add()
  }

  return (
    <PillPopover
      popover={popover}
      label="Add a connector by its address"
      triggerLabel="Add by address"
      triggerContent={<><Plus className="h-3.5 w-3.5 shrink-0" aria-hidden="true" /><span className="whitespace-nowrap">Add by address</span></>}
      triggerClassName="h-8.5 rounded-lg"
      placement="below"
      align="end"
      panelClassName="w-80"
    >
      <form onSubmit={submit} className="flex flex-col gap-2 p-3">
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
