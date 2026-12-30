// The Claude subscriptions of the usage section: a menu of which one Pi uses (and so is billed), switching to another,
// adding and removing one, the API key of each, and the banked limit resets of the one in use.
"use client"

import { useState, type ReactNode } from "react"
import { Zap } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { MenuPopover } from "@/components/ui/MenuPopover"
import { surfaceClass } from "@/components/ui/PillPopover"
import { SignInDialog } from "@/features/sign-in/SignInDialog"
import { useQuietResource, useResourceOnMount } from "@/hooks/useResource"
import { claudeAccountsResource, claudeApiKeysResource, refresh, refreshProviderUsage, removeClaudeAccount, resetProviderUsage, switchClaudeAccount, type UsageReset } from "@/lib/client"
import { ClaudeApiKeyDialog } from "./ClaudeApiKeyDialog"
import { formatReset } from "./formatReset"
import { cn, describeError } from "@/lib/utils"

const ROW_CLASS = "flex min-w-0 flex-1 items-center gap-2 rounded-md px-2 py-1 text-left focus-visible:-outline-offset-1"

const RESET_NAMES: Record<UsageReset["kind"], string> = { "5h": "5-hour", weekly: "weekly", model: "model", full: "full" }

const RESET_OUTCOMES: Record<string, string> = {
  reset: "Limits reset",
  already_used: "This reset was already used",
  not_limited: "Nothing to reset right now",
  cooldown: "Cooling down, try again later",
  ineligible: "This account cannot use the reset",
  unavailable: "Not confirmed, try again",
}

/** What spending a reset came to, or why it failed. The menu shows it, as the reset and its row may be gone by then. */
type ResetOutcome = { text: string; failed?: boolean }

/** Where the request id of an unconfirmed claim is stored: a retry with another id could spend a second reset. */
const claimKey = (account: string, grant: string) => `claude-reset-claim:${account}:${grant}`

export const minutesUntil = (time: string) => Math.max(0, Math.round((Date.parse(time) - Date.now()) / 60_000))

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
    // Also after a failure: the reset may be spent all the same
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

function ClaudeResets({ resets, account, onOutcome }: { resets: UsageReset[]; account: string; onOutcome: (outcome?: ResetOutcome) => void }) {
  return <div className="px-2 py-1 text-[10px]">
    {resets.map((reset) => <ResetRow key={reset.id} reset={reset} account={account} onOutcome={onOutcome} />)}
  </div>
}

async function refreshAccounts() {
  await Promise.all([refresh(claudeAccountsResource), refreshProviderUsage()])
}

const ROW_ACTION_CLASS = "rounded px-1 text-ink-faint hover:text-ink disabled:opacity-50"

/** Actions of an account's row, which take no room until the row is hovered or focused. */
function RowActions({ children }: { children: ReactNode }) {
  return <span className="flex w-0 shrink-0 overflow-hidden whitespace-nowrap group-focus-within/account:w-auto group-hover/account:w-auto pointer-coarse:w-auto">{children}</span>
}

/** A switch or removal under way. */
type AccountChange = { account: string; label: string }

/** Switches and removes accounts, one at a time, and says why the last change failed. */
function useAccountChange() {
  const [running, setRunning] = useState<AccountChange | null>(null)
  const [error, setError] = useState<string>()

  const change = async (label: string, account: string, action: (account: string) => Promise<void>) => {
    setRunning({ account, label })
    setError(undefined)
    try {
      await action(account)
      await refreshAccounts()
    } catch (cause) {
      setError(describeError(cause))
    } finally {
      setRunning(null)
    }
  }
  return { running, error, change, clearError: () => setError(undefined) }
}

function ClaudeAccounts({ changes, onOpenKey, onAdd }: { changes: ReturnType<typeof useAccountChange>; onOpenKey: (account: string) => void; onAdd: () => void }) {
  const { value: accounts, error: readError } = useResourceOnMount(claudeAccountsResource)
  const { value: credits, error: creditsError } = useResourceOnMount(claudeApiKeysResource)
  const [removing, setRemoving] = useState<string | null>(null)
  const { running, error, change } = changes
  const busy = running !== null

  const remove = async (account: string) => {
    await change("removing…", account, removeClaudeAccount)
    setRemoving(null)
  }

  // A key outlives its account's login and goes on paying, so it must stay removable
  const loginless = accounts || readError
    ? (credits ?? []).map(({ account }) => account).filter((account) => account !== accounts?.active && !accounts?.others.includes(account))
    : []
  const keyButton = (account: string) => <button aria-label={`API key of ${account}`} onClick={() => onOpenKey(account)} className={ROW_ACTION_CLASS}>API key</button>

  return <div role="group" aria-label="Claude accounts" className="text-[10px] text-ink-subtle">
    {accounts?.active && <div className="group/account flex items-center">
      <div aria-current="true" className={`${ROW_CLASS} text-ink`}><span className="min-w-0 flex-1 truncate">{accounts.active}</span></div>
      <RowActions>{keyButton(accounts.active)}</RowActions>
    </div>}
    {accounts?.others.map((account) => removing === account
      ? <div key={account} className="px-2"><InlineConfirm question={`Remove ${account}?`} busy={busy} onYes={() => void remove(account)} onNo={() => setRemoving(null)} /></div>
      : <div key={account} className="group/account flex items-center">
        <button aria-label={`Use ${account}`} disabled={busy} onClick={() => void change("switching…", account, switchClaudeAccount)} className={`${ROW_CLASS} hover:bg-hover hover:text-ink disabled:opacity-50`}>
          <span className="min-w-0 flex-1 truncate">{account}</span>
          {running?.account === account && <span role="status" className="shrink-0 animate-pulse text-[10px] text-ink-faint motion-reduce:animate-none">{running.label}</span>}
        </button>
        <RowActions>
          {keyButton(account)}
          <button aria-label={`Remove ${account}`} disabled={busy} onClick={() => setRemoving(account)} className={ROW_ACTION_CLASS}>Remove</button>
        </RowActions>
      </div>)}
    {loginless.map((account) => <div key={account} className="group/account flex items-center">
      <div className={ROW_CLASS}>
        <span className="min-w-0 flex-1 truncate">{account}</span><span className="shrink-0 text-ink-faint">API key only</span>
      </div>
      <RowActions>{keyButton(account)}</RowActions>
    </div>)}
    <button disabled={busy} onClick={onAdd} className={`${ROW_CLASS} w-full text-ink-faint hover:bg-hover hover:text-ink`}>Add account</button>
    <ErrorText className="px-2 text-[10px]">{error ?? readError ?? creditsError}</ErrorText>
  </div>
}

/** `children` (the provider's name) with the account in use beside it, which opens the menu of accounts and banked resets. Its owner keeps the accounts and keys loaded. */
export function ClaudeAccountMenu({ resets, children }: { resets: UsageReset[]; children: ReactNode }) {
  const accounts = useQuietResource(claudeAccountsResource, false)
  const credits = useQuietResource(claudeApiKeysResource, false)
  // Held here, as the menu may close before a change is done, closes under a dialog, and a spent reset leaves the report
  const changes = useAccountChange()
  const [keyOf, setKeyOf] = useState<string | null>(null)
  const [adding, setAdding] = useState(false)
  const [outcome, setOutcome] = useState<ResetOutcome>()
  const current = accounts?.active ?? "Accounts"

  return <>
    <MenuPopover
      className="flex items-center gap-2"
      trigger={(open, toggle) => <>
        {children}
        <button
          aria-label={`Claude accounts: ${current}${resets.length > 0 ? ", limit reset available" : ""}`} aria-expanded={open} onClick={toggle}
          className={cn("ml-auto flex min-w-0 items-center gap-1 rounded text-[10px] hover:text-ink", open ? "text-ink" : "text-ink-faint")}
        >
          {resets.length > 0 && <Zap aria-hidden className="h-3 w-3 shrink-0 text-ink" />}
          <span className="truncate">{current}</span>
        </button>
      </>}
    >
      {/* Opens upward: the usage section sits at the sidebar's foot */}
      {(shown, close) => shown && <div className={cn(surfaceClass, "motion-popover absolute inset-x-0 bottom-full z-20 mb-1 p-1")}>
        <ClaudeAccounts
          changes={changes}
          onOpenKey={(account) => { close(); setKeyOf(account) }}
          onAdd={() => { close(); setAdding(true) }}
        />
        {accounts?.active && resets.length > 0 && <ClaudeResets resets={resets} account={accounts.active} onOutcome={setOutcome} />}
        {outcome?.failed && <ErrorText className="px-2 text-[10px]">{outcome.text}</ErrorText>}
        {outcome && !outcome.failed && <p role="status" className="px-2 text-[10px] text-ink-faint">{outcome.text}</p>}
      </div>}
    </MenuPopover>
    {keyOf && <ClaudeApiKeyDialog account={keyOf} stored={credits?.find((credit) => credit.account === keyOf)} onClose={() => setKeyOf(null)} />}
    {adding && <SignInDialog login="claude:account" onClose={() => setAdding(false)} onDone={() => {
      setAdding(false)
      changes.clearError()
      void refreshAccounts()
    }} />}
  </>
}
