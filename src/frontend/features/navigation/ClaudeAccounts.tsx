// The Claude subscriptions in the usage section: which one Pi uses, switching to another, adding and removing one.
// - The list comes from `claudeAccountsResource`, read again on every opening: another host may have switched
// - Adding one is the shared sign-in (`features/sign-in`), which can be done after its dialog was closed
"use client"

import { useState } from "react"
import { Check, Plus, X } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { SignInDialog } from "@/features/sign-in/SignInDialog"
import { useResourceOnMount } from "@/hooks/useResource"
import { claudeAccountsResource, refresh, refreshProviderUsage, removeClaudeAccount, switchClaudeAccount } from "@/lib/client"
import { cn, describeError } from "@/lib/utils"

const ROW_CLASS = "flex min-w-0 flex-1 items-center gap-1.5 rounded px-1 py-0.5 text-left focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

/** Read the accounts anew, and the usage of the one Pi uses past its cache. */
async function refreshAccounts() {
  await Promise.all([refresh(claudeAccountsResource), refreshProviderUsage()])
}

export function ClaudeAccounts() {
  const { value: accounts, error: readError } = useResourceOnMount(claudeAccountsResource)
  const [busy, setBusy] = useState<string | null>(null)
  const [removing, setRemoving] = useState<string | null>(null)
  const [adding, setAdding] = useState(false)
  const [error, setError] = useState<string>()

  const change = async (account: string, action: (account: string) => Promise<void>) => {
    setBusy(account)
    setError(undefined)
    try {
      await action(account)
      await refreshAccounts()
    } catch (cause) {
      setError(describeError(cause))
    } finally {
      setBusy(null)
      setRemoving(null)
    }
  }

  return <div role="group" aria-label="Claude accounts" className="mb-1 px-1 text-[11px] text-ink-subtle">
    {accounts?.active && <div aria-current="true" className={cn(ROW_CLASS, "text-ink")}>
      <Check className="h-3 w-3 shrink-0" /><span className="truncate">{accounts.active}</span>
    </div>}
    {accounts?.others.map((account) => removing === account
      ? <div key={account} className="px-1"><InlineConfirm question={`Remove ${account}?`} busy={busy !== null} onYes={() => void change(account, removeClaudeAccount)} onNo={() => setRemoving(null)} /></div>
      : <div key={account} className="group/account flex items-center">
        <button aria-label={`Use ${account}`} disabled={busy !== null} onClick={() => void change(account, switchClaudeAccount)} className={cn(ROW_CLASS, "hover:bg-hover hover:text-ink disabled:opacity-50", busy === account && "animate-pulse motion-reduce:animate-none")}>
          <span className="w-3 shrink-0" /><span className="truncate">{account}</span>
        </button>
        <button aria-label={`Remove ${account}`} disabled={busy !== null} onClick={() => setRemoving(account)} className="shrink-0 rounded p-1 text-ink-faint opacity-0 transition-opacity hover:text-ink focus-visible:opacity-100 focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted group-hover/account:opacity-100 pointer-coarse:opacity-100">
          <X className="h-3 w-3" />
        </button>
      </div>)}
    <button disabled={busy !== null} onClick={() => setAdding(true)} className={cn(ROW_CLASS, "w-full text-ink-faint hover:bg-hover hover:text-ink")}>
      <Plus className="h-3 w-3 shrink-0" />Add account
    </button>
    <ErrorText className="px-1 text-[11px]">{error ?? readError}</ErrorText>
    {adding && <SignInDialog login="claude:account" onClose={() => setAdding(false)} onDone={() => {
      setAdding(false)
      void refreshAccounts()
    }} />}
  </div>
}
