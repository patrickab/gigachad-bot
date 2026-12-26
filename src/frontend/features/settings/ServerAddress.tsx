// The app's server address and mode (contracts desktop-app, desktop-mode): the first-start prompt shown instead
// of the app (`app/_components/AppEntry.tsx`) or of the phone UI (`app/m/layout.tsx`), and what changes them later: the settings
// rows (`SettingsMenu.tsx`), on the phone a sheet of the sessions list.
// - All store through `@/lib/platform`, which restarts the app on success, so every client reconnects; a refused
//   address or mode switch stays in the form with the reason
// - The dev mode loads the server origin's own frontend, so it is unavailable while no server origin is stored
// - The prompt renders before any backend request: nothing here may call the backend
"use client"

import { useState, type FormEvent, type ReactNode } from "react"
import { Code2, Pencil, Server } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { Switch } from "@/components/ui/Switch"
import { platform } from "@/lib/platform"
import { cn, describeError } from "@/lib/utils"

const ADDRESS_EXAMPLE = "https://host.tailnet.ts.net"
const INPUT_CLASS = "w-full rounded-md border border-divider bg-surface px-2 py-1 text-xs text-ink placeholder:text-ink-faint outline-none focus:border-divider-strong"
const BUTTON_CLASS = "rounded-full border border-divider bg-surface-elevated px-3 py-1 text-xs font-medium text-ink-muted transition-colors hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-ink-muted disabled:opacity-40"

/** Address input that stores what the user submits; the app restarts on success. */
export function ServerAddressForm({ initialAddress, autoFocus }: { initialAddress: string; autoFocus?: boolean }) {
  const [address, setAddress] = useState(initialAddress)
  const [error, setError] = useState<string | null>(null)

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    try {
      await platform.setServerOrigin(address)
    } catch (refusal) {
      setError(describeError(refusal))
    }
  }

  return (
    <form onSubmit={(event) => void submit(event)} className="flex flex-col gap-2">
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

/** Whether this is the app before its first server address: nothing may call the backend yet. */
export function isServerAddressMissing(): boolean {
  return platform.kind === "desktop" && platform.serverOrigin() === null
}

/** The phone UI, or the prompt while the app has no server address; for the browser only, the prerender knows no platform. */
export function ServerAddressGate({ children }: { children: ReactNode }) {
  return isServerAddressMissing() ? <ServerAddressPrompt /> : children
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

/** Settings row that shows whether the app runs the server's dev frontend and switches the mode; the app restarts. */
export function DesktopModeSetting({ rowClassName, labelClassName }: { rowClassName: string; labelClassName: string }) {
  const [error, setError] = useState<string | null>(null)
  const isDevMode = platform.mode() === "dev"
  const hasServerOrigin = platform.serverOrigin() !== null

  const toggle = async () => {
    setError(null)
    try {
      await platform.setMode(isDevMode ? "prod" : "dev")
    } catch (refusal) {
      setError(describeError(refusal))
    }
  }

  return (
    <div>
      <div className={rowClassName}>
        <div className={labelClassName}>
          <Code2 className="h-3.5 w-3.5" />
          Dev mode
        </div>
        <Switch label="Dev mode" checked={isDevMode} disabled={!isDevMode && !hasServerOrigin} onToggle={() => void toggle()} />
      </div>
      <ErrorText>{error}</ErrorText>
    </div>
  )
}
