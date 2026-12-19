// The desktop app's server address (contract desktop-app): the first-start prompt shown instead of the app
// (`app/_components/AppEntry.tsx`), and the settings row that changes it (`SettingsMenu.tsx`).
// - Both store the address through `@/lib/platform`, which normalizes it and reloads the app, so every client
//   reconnects; an address it refuses stays in the form with the reason
// - The prompt renders before any backend request: nothing here may call the backend
"use client"

import { useState, type FormEvent } from "react"
import { Pencil, Server } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { platform } from "@/lib/platform"
import { cn } from "@/lib/utils"

const ADDRESS_EXAMPLE = "https://host.tailnet.ts.net"
const INPUT_CLASS = "w-full rounded-md border border-divider bg-surface px-2 py-1 text-xs text-ink placeholder:text-ink-faint outline-none focus:border-divider-strong"
const BUTTON_CLASS = "rounded-full border border-divider bg-surface-elevated px-3 py-1 text-xs font-medium text-ink-muted transition-colors hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-ink-muted disabled:opacity-40"

/** Address input that stores what the user submits; the app reloads on success. */
function ServerAddressForm({ initialAddress, autoFocus }: { initialAddress: string; autoFocus?: boolean }) {
  const [address, setAddress] = useState(initialAddress)
  const [error, setError] = useState<string | null>(null)

  const submit = (event: FormEvent) => {
    event.preventDefault()
    try {
      platform.setServerOrigin(address)
    } catch (refusal) {
      setError(refusal instanceof Error ? refusal.message : String(refusal))
    }
  }

  return (
    <form onSubmit={submit} className="flex flex-col gap-2">
      <div className="flex items-center gap-2">
        <input
          aria-label="Server address"
          value={address}
          onChange={(event) => { setAddress(event.target.value); setError(null) }}
          placeholder={ADDRESS_EXAMPLE}
          spellCheck={false}
          autoFocus={autoFocus}
          className={INPUT_CLASS}
        />
        <button type="submit" disabled={!address.trim()} className={BUTTON_CLASS}>Connect</button>
      </div>
      <ErrorText>{error}</ErrorText>
    </form>
  )
}

/** Full-window prompt for the server address, shown by the desktop app before it reaches any backend. */
export function ServerAddressPrompt() {
  return (
    <div id="main-content" className="flex h-dvh items-center justify-center p-6">
      <div className="flex w-full max-w-sm flex-col gap-3 rounded-xl bg-surface-elevated p-4 shadow-[var(--shadow-md)]">
        <div className="flex items-center gap-2 text-sm font-medium text-ink">
          <Server className="h-4 w-4" />
          Server address
        </div>
        <p className="text-xs text-ink-subtle">The GigaChad server this app connects to, for example {ADDRESS_EXAMPLE}.</p>
        <ServerAddressForm initialAddress="" autoFocus />
      </div>
    </div>
  )
}

/** Settings row with the current server address and a form to change it; for the desktop app, where one is stored. */
export function ServerAddressSetting({ rowClassName, labelClassName }: { rowClassName: string; labelClassName: string }) {
  const [isEditing, setIsEditing] = useState(false)
  const serverOrigin = platform.serverOrigin() ?? ""

  return (
    <div>
      <div className={rowClassName}>
        <div className={cn(labelClassName, "min-w-0")}>
          <Server className="h-3.5 w-3.5 shrink-0" />
          <span className="truncate" title={serverOrigin}>{serverOrigin}</span>
        </div>
        <button aria-label="Change server address" onClick={() => setIsEditing((editing) => !editing)} className="p-0.5 rounded hover:bg-hover text-ink-faint hover:text-ink transition-colors">
          <Pencil className="h-3 w-3" />
        </button>
      </div>
      {isEditing && <div className="pt-1 pb-1"><ServerAddressForm initialAddress={serverOrigin} autoFocus /></div>}
    </div>
  )
}
