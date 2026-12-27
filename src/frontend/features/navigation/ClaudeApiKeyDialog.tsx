// The API key of one Claude account: entering, replacing and removing it. The stored key itself never comes back.
"use client"

import { useState, type FormEvent } from "react"
import { KeyRound } from "lucide-react"
import { FIELD_CLASS, PRIMARY_BUTTON_CLASS, QUIET_BUTTON_CLASS } from "@/components/ui/controlClasses"
import { ErrorText } from "@/components/ui/ErrorText"
import { Field } from "@/components/ui/Field"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { claudeApiKeysResource, refresh, removeClaudeApiKey, saveClaudeApiKey, type ApiCredit } from "@/lib/client"
import { describeError } from "@/lib/utils"

/** `stored`: the account's present key, undefined without one. */
export function ClaudeApiKeyDialog({ account, stored, onClose }: { account: string; stored: ApiCredit | undefined; onClose: () => void }) {
  const [key, setKey] = useState("")
  const [monthlyUsd, setMonthlyUsd] = useState(stored ? String(stored.monthly_usd) : "")
  const [renewalDay, setRenewalDay] = useState(stored ? String(stored.renewal_day) : "")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string>()
  const isComplete = key.trim() !== "" && Number(monthlyUsd) > 0 && renewalDay !== ""

  const settle = async (action: () => Promise<void>) => {
    setBusy(true)
    setError(undefined)
    try {
      await action()
      await refresh(claudeApiKeysResource)
      onClose()
    } catch (cause) {
      setError(describeError(cause))
      setBusy(false)
    }
  }

  const save = (event: FormEvent) => {
    event.preventDefault()
    if (isComplete && !busy) void settle(() => saveClaudeApiKey(account, key.trim(), Number(monthlyUsd), Number(renewalDay)))
  }

  return <FloatingWindow variant="dialog" title="API key" icon={KeyRound} label={`API key of ${account}`} onClose={onClose}>
    <form onSubmit={save} className="flex flex-col gap-3 p-4">
      <p className="text-xs text-ink-subtle">
        <span className="break-words text-ink">{account}</span>. Its credits are spent once every Claude subscription is used up.
      </p>
      <Field label={stored ? `Key, now …${stored.key_ending}` : "Key"}>
        <input
          type="password" aria-label="API key" autoComplete="off" spellCheck={false} autoFocus disabled={busy}
          value={key} onChange={(event) => setKey(event.target.value)} className={FIELD_CLASS}
        />
      </Field>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Monthly credit in $">
          <input
            type="number" aria-label="Monthly credit in $" min="0.01" step="any" disabled={busy}
            value={monthlyUsd} onChange={(event) => setMonthlyUsd(event.target.value)} className={FIELD_CLASS}
          />
        </Field>
        <Field label="Day of the month it renews">
          <input
            type="number" aria-label="Day of the month it renews" min="1" max="31" step="1" disabled={busy}
            value={renewalDay} onChange={(event) => setRenewalDay(event.target.value)} className={FIELD_CLASS}
          />
        </Field>
      </div>
      <ErrorText>{error}</ErrorText>
      <div className="flex justify-end gap-1">
        {stored && <button type="button" disabled={busy} onClick={() => void settle(() => removeClaudeApiKey(account))} className={`${QUIET_BUTTON_CLASS} mr-auto`}>Remove key</button>}
        <button type="submit" disabled={busy || !isComplete} className={PRIMARY_BUTTON_CLASS}>{stored ? "Replace" : "Save"}</button>
      </div>
    </form>
  </FloatingWindow>
}
