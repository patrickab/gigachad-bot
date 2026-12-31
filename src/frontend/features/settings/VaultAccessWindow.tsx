// The "Passkeys and secrets" window: what agents may use of Bitwarden and 1Password, on every host of the gigachad network.
"use client"

import { useEffect, useState, type FormEvent } from "react"
import { KeyRound, Plus, X } from "lucide-react"
import { SMALL_FIELD_CLASS } from "@/components/ui/controlClasses"
import { ErrorText } from "@/components/ui/ErrorText"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { IconButton } from "@/components/ui/IconButton"
import { Switch } from "@/components/ui/Switch"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { fetchVaultAccess, removeVaultAccess, saveAllowedSecret, savePasskeyAccess, type VaultAccessEntry } from "@/lib/client"
import { describeError } from "@/lib/utils"

const HEADING_CLASS = "text-xs font-medium text-ink"
const HINT_CLASS = "text-xs text-ink-faint"

function EntryRow({ entry, detail, onToggle, onRemove }: {
  entry: VaultAccessEntry
  detail: string
  onToggle?: () => void
  onRemove: () => void
}) {
  return (
    <li className="flex items-center gap-3 py-1.5">
      <div className="min-w-0 flex-1">
        <p className="truncate text-xs text-ink">{entry.name}</p>
        <p className="truncate text-[10px] text-ink-faint">{detail}</p>
      </div>
      {onToggle && <Switch label={`Always allow ${entry.name}`} checked={entry.isAlwaysAllowed} onToggle={onToggle} />}
      <IconButton icon={X} label={`Remove ${entry.name}`} onClick={onRemove} />
    </li>
  )
}

export function VaultAccessWindow({ onClose }: { onClose: () => void }) {
  const [entries, setEntries] = useState<VaultAccessEntry[] | null>(null)
  const [readError, setReadError] = useState("")
  const [name, setName] = useState("")
  const [reference, setReference] = useState("")

  useEffect(() => {
    fetchVaultAccess().then(setEntries).catch((cause: unknown) => setReadError(describeError(cause)))
  }, [])

  const { run, pending, error } = useAsyncAction(async (change: () => Promise<void>) => {
    await change()
    setEntries(await fetchVaultAccess())
  }, "The change could not be saved")

  const add = async (event: FormEvent) => {
    event.preventDefault()
    if (!await run(() => saveAllowedSecret(name.trim(), reference.trim()))) return
    setName("")
    setReference("")
  }

  const passkeys = entries?.filter(({ kind }) => kind === "passkey") ?? []
  const secrets = entries?.filter(({ kind }) => kind === "secret") ?? []

  return (
    <FloatingWindow onClose={onClose} title="Passkeys and secrets" icon={KeyRound}>
      <div className="flex min-h-64 flex-1 flex-col gap-5 overflow-y-auto px-4 py-3">
        <section aria-label="Passkeys">
          <h3 className={HEADING_CLASS}>Passkeys of agents</h3>
          <p className={HINT_CLASS}>Switched on, agents sign in without asking you. To add one, ask an agent to create a passkey for a site.</p>
          <ul className="mt-1 divide-y divide-divider/50">
            {passkeys.map((entry) => (
              <EntryRow key={entry.name} entry={entry} detail={entry.isAlwaysAllowed ? "Always allowed" : "Asks every time"}
                onToggle={() => void run(() => savePasskeyAccess(entry.name, !entry.isAlwaysAllowed))}
                onRemove={() => void run(() => removeVaultAccess(entry))} />
            ))}
          </ul>
        </section>
        <section aria-label="Secrets">
          <h3 className={HEADING_CLASS}>Secrets agents use without asking</h3>
          <p className={HINT_CLASS}>Agents see the name, never the value.</p>
          <ul className="mt-1 divide-y divide-divider/50">
            {secrets.map((entry) => (
              <EntryRow key={entry.name} entry={entry} detail={entry.reference} onRemove={() => void run(() => removeVaultAccess(entry))} />
            ))}
          </ul>
          <form onSubmit={(event) => void add(event)} className="mt-2 flex items-center gap-2">
            <input value={name} onChange={(event) => setName(event.target.value.toUpperCase())} aria-label="Name" placeholder="GITHUB_TOKEN" spellCheck={false} className={SMALL_FIELD_CLASS} />
            <input value={reference} onChange={(event) => setReference(event.target.value)} aria-label="Reference" placeholder="bw://item/field or op://vault/item/field" spellCheck={false} className={SMALL_FIELD_CLASS} />
            <button type="submit" aria-label="Add secret" disabled={pending || !name.trim() || !reference.trim()} className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-ink-subtle transition-colors hover:bg-hover hover:text-ink disabled:pointer-events-none disabled:opacity-40">
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </form>
        </section>
        <ErrorText>{readError || error}</ErrorText>
      </div>
    </FloatingWindow>
  )
}
