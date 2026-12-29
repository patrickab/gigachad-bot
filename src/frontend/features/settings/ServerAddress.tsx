// The app's server address and dev mode: the first-start prompt and the controls that change them later.
// A change restarts the app; a refused one stays in the form with the reason.
"use client"

import { useState, type FormEvent, type ReactNode } from "react"
import { Code2, Pencil, Server } from "lucide-react"
import { PRIMARY_BUTTON_CLASS, SMALL_FIELD_CLASS, SMALL_ICON_BUTTON_CLASS } from "@/components/ui/controlClasses"
import { ErrorText } from "@/components/ui/ErrorText"
import { Switch } from "@/components/ui/Switch"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { platform } from "@/lib/platform"
import { cn } from "@/lib/utils"

const ADDRESS_EXAMPLE = "https://host.tailnet.ts.net"

export function ServerAddressForm({ initialAddress, autoFocus }: { initialAddress: string; autoFocus?: boolean }) {
  const [address, setAddress] = useState(initialAddress)
  const { run: connect, pending: isConnecting, error, setError } = useAsyncAction(() => platform.setServerOrigin(address), "Could not change the server address")

  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (!isConnecting) void connect()
  }

  return (
    <form onSubmit={submit} className="flex flex-col gap-2">
      <div className="flex items-center gap-2">
        <input
          aria-label="Server address"
          value={address}
          onChange={(event) => { setAddress(event.target.value); setError("") }}
          placeholder={ADDRESS_EXAMPLE}
          spellCheck={false}
          autoFocus={autoFocus}
          className={SMALL_FIELD_CLASS}
        />
        <button type="submit" disabled={isConnecting || !address.trim()} className={cn(PRIMARY_BUTTON_CLASS, "py-1")}>Connect</button>
      </div>
      <ErrorText>{error}</ErrorText>
    </form>
  )
}

// While true, nothing may call the backend
export function isServerAddressMissing(): boolean {
  return platform.kind === "desktop" && platform.serverOrigin() === null
}

// Client only: the prerender knows no platform
export function ServerAddressGate({ children }: { children: ReactNode }) {
  return isServerAddressMissing() ? <ServerAddressPrompt /> : children
}

// Renders before any backend is known: must not call one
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

export function ServerAddressSetting({ rowClassName, labelClassName }: { rowClassName: string; labelClassName: string }) {
  const [isEditing, setIsEditing] = useState(false)
  const serverOrigin = platform.serverOrigin() ?? ""

  return (
    <div>
      <div className={rowClassName}>
        <div className={cn(labelClassName, "min-w-0")}>
          <Server className="h-3.5 w-3.5 shrink-0" />
          <span className="truncate">{serverOrigin}</span>
        </div>
        <button aria-label="Change server address" onClick={() => setIsEditing((editing) => !editing)} className={SMALL_ICON_BUTTON_CLASS}>
          <Pencil className="h-3 w-3" />
        </button>
      </div>
      {isEditing && <div className="pt-1 pb-1"><ServerAddressForm initialAddress={serverOrigin} autoFocus /></div>}
    </div>
  )
}

export function DesktopModeSetting({ rowClassName, labelClassName }: { rowClassName: string; labelClassName: string }) {
  const isDevMode = platform.mode() === "dev"
  const hasServerOrigin = platform.serverOrigin() !== null
  const { run: toggle, pending: isSwitching, error } = useAsyncAction(() => platform.setMode(isDevMode ? "prod" : "dev"), "Could not switch dev mode")

  return (
    <div>
      <div className={rowClassName}>
        <div className={labelClassName}>
          <Code2 className="h-3.5 w-3.5" />
          Dev mode
        </div>
        <Switch label="Dev mode" checked={isDevMode} disabled={isSwitching || (!isDevMode && !hasServerOrigin)} onToggle={() => void toggle()} />
      </div>
      <ErrorText>{error}</ErrorText>
    </div>
  )
}
