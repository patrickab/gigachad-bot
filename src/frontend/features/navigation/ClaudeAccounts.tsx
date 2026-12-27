// The Claude subscriptions of the usage section: a list of which one Pi uses (and so is billed), switching to another,
// adding and removing one, the API key of each, and the banked limit resets of the one in use.
// - The list comes from `claudeAccountsResource`, read again on every opening of the list: another host may have switched
// - Adding one is the shared sign-in (`features/sign-in`), which can be done after its dialog was closed
"use client"

import { useState } from "react"
import { Check, KeyRound, Plus, X, Zap } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { SignInDialog } from "@/features/sign-in/SignInDialog"
import { useResourceOnMount } from "@/hooks/useResource"
import { claudeAccountsResource, claudeApiKeysResource, refresh, refreshProviderUsage, removeClaudeAccount, resetProviderUsage, switchClaudeAccount, type UsageReset } from "@/lib/client"
import { ClaudeApiKeyDialog } from "./ClaudeApiKeyDialog"
import { formatReset } from "./formatReset"
import { cn, describeError } from "@/lib/utils"

const ROW_CLASS = "flex min-w-0 flex-1 items-center gap-2 rounded-md px-2 py-0.5 text-left focus-visible:-outline-offset-1"

const RESET_NAMES: Record<UsageReset["kind"], string> = { "5h": "5-hour", weekly: "weekly", model: "model", full: "full" }

const RESET_OUTCOMES: Record<string, string> = {
  reset: "Limits reset",
  already_used: "This reset was already used",
  not_limited: "Nothing to reset right now",
  cooldown: "Cooling down, try again later",
  ineligible: "This account cannot use the reset",
  unavailable: "Not confirmed, try again",
}

/** What a redemption came to, or why it failed: shown by the parent, which outlives the grant and the expanded row. */
export type ResetOutcome = { text: string; failed?: boolean }

/**
 * Where the request id of a claim Anthropic has not settled is kept, by account and grant: a retry must repeat it, else it
 * can spend a second reset. Session storage keeps it over a reload.
 */
const claimKey = (account: string, grant: string) => `claude-reset-claim:${account}:${grant}`

export const minutesUntil = (time: string) => Math.max(0, Math.round((Date.parse(time) - Date.now()) / 60_000))

/** One banked reset: redeeming asks first, since it cannot be taken back. */
function ResetRow({ reset, account, onOutcome }: { reset: UsageReset; account: string; onOutcome: (outcome?: ResetOutcome) => void }) {
  const [asking, setAsking] = useState(false)
  const [busy, setBusy] = useState(false)
  const name = `${RESET_NAMES[reset.kind]} reset`
  const minutes = reset.ends_at ? minutesUntil(reset.ends_at) : null

  const redeem = async () => {
    const claim = claimKey(account, reset.id)
    const id = sessionStorage.getItem(claim) ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`
    sessionStorage.setItem(claim, id)
    setBusy(true)
    onOutcome(undefined)
    try {
      const result = await resetProviderUsage(account, reset.id, id)
      if (result !== "unavailable") sessionStorage.removeItem(claim)
      onOutcome({ text: RESET_OUTCOMES[result] ?? result })
      setAsking(false)
    } catch (cause) {
      onOutcome({ text: describeError(cause), failed: true })
    }
    // Also after a failure: the reset may have been spent all the same.
    await refreshProviderUsage()
    setBusy(false)
  }

  return <div>
    {asking
      ? <InlineConfirm question={`Spend a ${name} of ${account}?`} busy={busy} onYes={() => void redeem()} onNo={() => setAsking(false)} />
      : <button
        onClick={() => { onOutcome(undefined); setAsking(true) }}
        className="flex items-center gap-1 rounded text-ink-muted hover:text-ink"
      >
        <Zap className="h-3 w-3 shrink-0" />Use {name}
        <span className="text-ink-faint">· {reset.count} left{minutes != null && `, ends in ${formatReset(minutes)}`}</span>
      </button>}
  </div>
}

export function ClaudeResets({ resets, onOutcome }: { resets: UsageReset[]; onOutcome: (outcome?: ResetOutcome) => void }) {
  const { value: accounts, error } = useResourceOnMount(claudeAccountsResource)
  const account = accounts?.active
  return <div className="mb-1 px-2 text-[10px]">
    {account && resets.map((reset) => <ResetRow key={reset.id} reset={reset} account={account} onOutcome={onOutcome} />)}
    <ErrorText className="text-[10px]">{error}</ErrorText>
  </div>
}

/** Read the accounts anew, and the usage of the one Pi uses past its cache. */
async function refreshAccounts() {
  await Promise.all([refresh(claudeAccountsResource), refreshProviderUsage()])
}

/** Opens the API key of `account`; an account that has one shows it without hovering. */
function ApiKeyButton({ account, hasKey, onOpen }: { account: string; hasKey: boolean; onOpen: () => void }) {
  return <button
    aria-label={`API key of ${account}`} onClick={onOpen}
    className={cn("shrink-0 rounded p-1 hover:text-ink", hasKey
      ? "text-ink-muted"
      : "text-ink-faint opacity-0 transition-opacity focus-visible:opacity-100 group-hover/account:opacity-100 pointer-coarse:opacity-100")}
  >
    <KeyRound className="h-3 w-3" />
  </button>
}

/** The accounts below Anthropic's name, on one left edge with it and the limits. */
export function ClaudeAccounts() {
  const { value: accounts, error: readError } = useResourceOnMount(claudeAccountsResource)
  const { value: credits, error: creditsError } = useResourceOnMount(claudeApiKeysResource)
  const [keyOf, setKeyOf] = useState<string | null>(null)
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

  const creditOf = (account: string) => credits?.find((credit) => credit.account === account)
  // A key outlives its account's login and goes on paying, so it must stay removable
  const loginless = accounts || readError
    ? (credits ?? []).map(({ account }) => account).filter((account) => account !== accounts?.active && !accounts?.others.includes(account))
    : []
  const keyButton = (account: string) => <ApiKeyButton account={account} hasKey={creditOf(account) !== undefined} onOpen={() => setKeyOf(account)} />

  return <div role="group" aria-label="Claude accounts" className="pl-2 text-[10px] text-ink-subtle">
    {accounts?.active && <div className="group/account flex items-center">
      <div aria-current="true" className={`${ROW_CLASS} text-ink`}>
        <span className="min-w-0 flex-1 truncate" title={accounts.active}>{accounts.active}</span><Check aria-hidden className="h-3 w-3 shrink-0" />
      </div>
      {keyButton(accounts.active)}
    </div>}
    {accounts?.others.map((account) => removing === account
      ? <div key={account} className="px-2"><InlineConfirm question={`Remove ${account}?`} busy={busy !== null} onYes={() => void change(account, removeClaudeAccount)} onNo={() => setRemoving(null)} /></div>
      : <div key={account} className="group/account flex items-center">
        <button aria-label={`Use ${account}`} disabled={busy !== null} onClick={() => void change(account, switchClaudeAccount)} className={`${ROW_CLASS} hover:bg-hover hover:text-ink disabled:opacity-50`}>
          <span className="min-w-0 flex-1 truncate" title={account}>{account}</span>
          {busy === account && <span role="status" className="shrink-0 animate-pulse text-[10px] text-ink-faint motion-reduce:animate-none">switching…</span>}
        </button>
        {keyButton(account)}
        <button aria-label={`Remove ${account}`} disabled={busy !== null} onClick={() => setRemoving(account)} className="shrink-0 rounded p-1 text-ink-faint opacity-0 transition-opacity hover:text-ink focus-visible:opacity-100 group-hover/account:opacity-100 pointer-coarse:opacity-100">
          <X className="h-3 w-3" />
        </button>
      </div>)}
    {loginless.map((account) => <div key={account} className="group/account flex items-center">
      <div className={ROW_CLASS}>
        <span className="min-w-0 flex-1 truncate" title={account}>{account}</span><span className="shrink-0 text-ink-faint">API key only</span>
      </div>
      {keyButton(account)}
    </div>)}
    <button disabled={busy !== null} onClick={() => setAdding(true)} className={`${ROW_CLASS} w-full text-ink-faint hover:bg-hover hover:text-ink`}>
      <Plus className="h-3 w-3 shrink-0" />Add account
    </button>
    <ErrorText className="px-2 text-[10px]">{error ?? readError ?? creditsError}</ErrorText>
    {keyOf && <ClaudeApiKeyDialog account={keyOf} stored={creditOf(keyOf)} onClose={() => setKeyOf(null)} />}
    {adding && <SignInDialog login="claude:account" onClose={() => setAdding(false)} onDone={() => {
      setAdding(false)
      void refreshAccounts()
    }} />}
  </div>
}
