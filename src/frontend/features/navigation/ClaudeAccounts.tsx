// The Claude subscriptions in the usage section: which one Pi uses, switching to another, adding and removing one.
// - The list comes from `claudeAccountsResource`, read again on every opening: another host may have switched
// - Signing in happens on Anthropic's page, whose code the dialog takes; a refused code needs a new page
"use client"

import { useEffect, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { Check, Plus, UserPlus, X } from "lucide-react"
import { Dialog } from "@/components/ui/Dialog"
import { ErrorText } from "@/components/ui/ErrorText"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { useResourceOnMount } from "@/hooks/useResource"
import { claudeAccountsResource, finishClaudeSignIn, refresh, refreshProviderUsage, removeClaudeAccount, startClaudeSignIn, switchClaudeAccount } from "@/lib/client"
import { copyText } from "@/lib/copyText"
import { cn, describeError } from "@/lib/utils"

const ROW_CLASS = "flex min-w-0 flex-1 items-center gap-1.5 rounded px-1 py-0.5 text-left focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

function AddAccountDialog({ onClose, onAdded }: { onClose: () => void; onAdded: () => void }) {
  const [url, setUrl] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const [copiedUrl, setCopiedUrl] = useState<string>()
  const [code, setCode] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string>()
  const codeRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    let isCurrent = true
    startClaudeSignIn().then(
      (page) => { if (isCurrent) setUrl(page) },
      (cause: unknown) => { if (isCurrent) setError(describeError(cause)) },
    )
    return () => { isCurrent = false }
  }, [attempt])

  const finish = async () => {
    setBusy(true)
    setError(undefined)
    try {
      await finishClaudeSignIn(code.trim())
      onAdded()
    } catch (cause) {
      setError(describeError(cause))
      setCode("")
      setUrl(null)
      setAttempt((current) => current + 1)
    } finally {
      setBusy(false)
    }
  }

  return <Dialog open onClose={onClose} icon={UserPlus} title="Add Claude account" initialFocusRef={codeRef}>
    <form className="space-y-3 px-5 pb-5 text-xs" onSubmit={(event) => { event.preventDefault(); if (url && code.trim() && !busy) void finish() }}>
      <p className="text-ink-muted">
        {url
          ? <a href={url} target="_blank" rel="noreferrer" className="text-ink underline underline-offset-2">Sign in on claude.ai</a>
          : <span className="text-ink-faint">Sign in on claude.ai</span>}
        {" "}and paste the code it shows. The page takes the account your browser is signed in to: for another one, copy the link into a private window.
      </p>
      <button type="button" disabled={!url} onClick={() => { if (url) { copyText(url); setCopiedUrl(url) } }} className="rounded-lg border border-divider px-3 py-1.5 text-ink-muted hover:text-ink disabled:opacity-40">
        {url && copiedUrl === url ? "Link copied" : "Copy link"}
      </button>
      <input
        ref={codeRef} aria-label="Code" value={code} onChange={(event) => setCode(event.target.value)} autoComplete="off" spellCheck={false}
        className="w-full rounded-lg border border-divider bg-surface/60 px-3 py-2.5 text-sm text-ink outline-none transition-all focus:border-ink-muted"
      />
      <ErrorText>{error}</ErrorText>
      <div className="flex justify-end">
        <button disabled={!url || !code.trim() || busy} className="rounded-lg bg-ink px-3 py-1.5 text-paper disabled:opacity-40">{busy ? "Adding…" : "Add"}</button>
      </div>
    </form>
  </Dialog>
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
      await Promise.all([refresh(claudeAccountsResource), refreshProviderUsage()])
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
    {/* In the body: the sidebar is a layer of its own, below a chat's composer */}
    {adding && createPortal(<AddAccountDialog onClose={() => setAdding(false)} onAdded={() => {
      setAdding(false)
      void refresh(claudeAccountsResource)
    }} />, document.body)}
  </div>
}
