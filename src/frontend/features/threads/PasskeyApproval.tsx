// What the user answers when an agent wants to use the passkey of a site or to register one of its own there.
"use client"

import { useState } from "react"
import type { PasskeyApprovalAnswer, OpenSecretRequest } from "@/lib/domain/threads"

type Vault = NonNullable<PasskeyApprovalAnswer["vault"]>

const VAULTS: { vault: Vault; label: string }[] = [
  { vault: "bitwarden", label: "Save in Bitwarden" },
  { vault: "onePassword", label: "Save in 1Password" },
]

export const isPasskeyRequest = ({ kind }: OpenSecretRequest) => kind !== "secret"

export const passkeyRequestTitle = ({ kind, name }: OpenSecretRequest) =>
  kind === "create_passkey" ? `Create a passkey for agents on ${name}?` : `Sign in to ${name} with the agents' passkey?`

export function PasskeyApproval({ request, isBusy, onApprove, onDecline, primaryClassName, quietClassName }: {
  request: OpenSecretRequest
  isBusy: boolean
  onApprove: (approval: PasskeyApprovalAnswer) => void
  onDecline: () => void
  primaryClassName: string
  quietClassName: string
}) {
  const [isAlwaysAllowed, setIsAlwaysAllowed] = useState(false)
  return (
    <div className="flex flex-wrap items-center justify-end gap-1.5">
      {request.kind === "create_passkey" && (
        <label className="mr-auto flex items-center gap-1.5 text-xs text-ink-subtle">
          <input type="checkbox" checked={isAlwaysAllowed} disabled={isBusy} onChange={(event) => setIsAlwaysAllowed(event.target.checked)} />
          Use it without asking
        </label>
      )}
      <button type="button" disabled={isBusy} onClick={onDecline} className={quietClassName}>Decline</button>
      {request.kind === "create_passkey"
        ? VAULTS.map(({ vault, label }) => (
          <button key={vault} type="button" disabled={isBusy} onClick={() => onApprove({ vault, isAlwaysAllowed })} className={primaryClassName}>{label}</button>
        ))
        : <>
          <button type="button" disabled={isBusy} onClick={() => onApprove({ isAlwaysAllowed: true })} className={quietClassName}>Always for this site</button>
          <button type="button" disabled={isBusy} onClick={() => onApprove({ isAlwaysAllowed: false })} className={primaryClassName}>Once</button>
        </>}
    </div>
  )
}
