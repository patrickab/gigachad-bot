// The right side of the store for an agent, a skill or a connector: what it is and brings, and installing, updating and removing it.
// - Until the detail is read, which can take a download, the list's entry stands in for it and nothing can be installed
// - A detail that cannot be read offers no install, but an installed item can still be removed
// - Trap: addresses come from outside, so only web addresses become links
"use client"

import { useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { StatusDot } from "@/components/ui/StatusDot"
import { SignInControl } from "@/features/sign-in/SignInControl"
import { useResourceOnMount } from "@/hooks/useResource"
import type { StoreItem, StoreItemDetail } from "@/lib/client"
import type { StoreEntry } from "./defineStoreTab"
import { libraryItemId, libraryItemResource, renewComposerAgents, runLibraryAction, useLibraryAction, type LibraryAction } from "./libraryItems"
import { CopyRow, StoreButton, StoreChips, StoreDetail, StoreSection } from "./StoreDetail"

/** The catalogue of the owner's own agents. */
export const OWN_CATALOGUE = "own"
const OWN_AGENTS_FOLDER = "~/.os/chezmoi/dot_agents/agents/"
const WEB_ADDRESS = /^https?:\/\//i

const PROGRESS_TEXT: Record<LibraryAction, string> = { install: "Installing…", update: "Updating…", remove: "Removing…" }

export interface LibraryEntry extends StoreEntry {
  item: StoreItem
}

export function toLibraryEntry(item: StoreItem): LibraryEntry {
  const { name, description, source, group, state } = item
  return {
    id: libraryItemId(item),
    name,
    description,
    source: group ? `${source} · ${group}` : source,
    state,
    item,
  }
}

function removalQuestion(item: StoreItem, hasLogins: boolean): string {
  const consequence = item.kind === "agent" ? "Threads already running with it keep it." : "Threads already running with an agent that names it keep it."
  const loginNote = hasLogins ? " A sign-in stays: sign out first to end it." : ""
  return `Remove ${item.name}? ${consequence}${loginNote}`
}

export function LibraryDetail({ entry, onChanged }: { entry: LibraryEntry; onChanged: () => void }) {
  const [attempt, setAttempt] = useState(0)
  // A new mount reads again and shows that it does
  return <LibraryItemView key={attempt} entry={entry} onChanged={onChanged} onRetry={() => setAttempt(attempt + 1)} />
}

function LibraryItemView({ entry, onChanged, onRetry }: { entry: LibraryEntry; onChanged: () => void; onRetry: () => void }) {
  const { value: detail, error: readError } = useResourceOnMount(libraryItemResource(entry.id))
  const { running, error: actionError } = useLibraryAction(entry.id)
  const [isAskingRemoval, setIsAskingRemoval] = useState(false)

  const item = detail ?? entry.item
  const isReading = !detail && !readError
  const progress = running ? PROGRESS_TEXT[running] : isReading ? "Loading details…" : null
  const start = (action: LibraryAction) => {
    setIsAskingRemoval(false)
    void runLibraryAction(item, action, onChanged)
  }

  return (
    <StoreDetail
      entry={toLibraryEntry(item)}
      links={item.url && WEB_ADDRESS.test(item.url) ? [{ label: "Source", href: item.url }] : []}
      actions={<>
        {progress && <span role="status" className="flex items-center gap-2 text-xs text-ink-muted"><StatusDot tone="active" />{progress}</span>}
        <ItemActions
          item={item}
          isBusy={running !== null}
          isRead={detail !== undefined}
          hasFailed={readError !== null}
          onStart={start}
          onAskRemoval={() => setIsAskingRemoval(true)}
        />
      </>}
      status={<>
        {isAskingRemoval && <div className="max-w-prose">
          <InlineConfirm
            question={removalQuestion(item, Boolean(detail?.logins.length))}
            onYes={() => start("remove")}
            onNo={() => setIsAskingRemoval(false)}
          />
        </div>}
        <ErrorText className="max-w-prose break-words">{actionError}</ErrorText>
        {readError && <div className="flex items-start gap-3">
          <ErrorText className="min-w-0 max-w-prose break-words py-1.5">{readError}</ErrorText>
          <StoreButton onClick={onRetry}>Try again</StoreButton>
        </div>}
      </>}
    >
      {detail && <ItemBody detail={detail} />}
    </StoreDetail>
  )
}

function ItemActions({ item, isBusy, isRead, hasFailed, onStart, onAskRemoval }: {
  item: StoreItem
  isBusy: boolean
  isRead: boolean
  hasFailed: boolean
  onStart: (action: LibraryAction) => void
  onAskRemoval: () => void
}) {
  if (item.catalogue === OWN_CATALOGUE) return null
  const isInstallDisabled = isBusy || !isRead
  return <>
    {item.state === "available" && !hasFailed && <StoreButton primary disabled={isInstallDisabled} onClick={() => onStart("install")}>Install</StoreButton>}
    {item.state === "update_available" && !hasFailed && <StoreButton primary disabled={isInstallDisabled} onClick={() => onStart("update")}>Update</StoreButton>}
    {item.installedId !== null && <StoreButton disabled={isBusy} onClick={onAskRemoval}>Remove</StoreButton>}
  </>
}

function ItemBody({ detail }: { detail: StoreItemDetail }) {
  const { kind, contains, connection, unapplied, logins } = detail
  const isWebConnection = connection !== null && WEB_ADDRESS.test(connection)
  return <>
    {logins.length > 0 && <StoreSection title="Sign-in">
      <ul className="flex max-w-prose flex-col gap-2">
        {logins.map((login) => <li key={login} className="flex items-start gap-3 text-xs">
          {kind === "agent" && <span className="w-32 shrink-0 break-words text-ink">{loginName(login)}</span>}
          <div className="min-w-0 flex-1"><SignInControl login={login} onChanged={renewComposerAgents} /></div>
        </li>)}
      </ul>
    </StoreSection>}
    <ItemUsage item={detail} />
    {contains.skills.length > 0 && <StoreSection title="Skills"><StoreChips names={contains.skills} /></StoreSection>}
    {contains.connectors.length > 0 && <StoreSection title="Connectors"><StoreChips names={contains.connectors} /></StoreSection>}
    {connection !== null && <StoreSection title="Connection">
      <CopyRow label={isWebConnection ? "Address" : "Runs"} text={connection} copyLabel={isWebConnection ? "Copy address" : "Copy command"} />
    </StoreSection>}
    {unapplied.length > 0 && <StoreSection title="Without effect here">
      <dl className="flex max-w-prose flex-col gap-2 text-xs">
        {unapplied.map(({ field, text }, index) => <div key={index}>
          <dt className="break-words font-mono text-[11px] text-ink">{field}</dt>
          <dd className="break-words text-ink-muted">{text}</dd>
        </div>)}
      </dl>
    </StoreSection>}
  </>
}

/** `notion` of `connector:notion`. */
function loginName(login: string): string {
  return login.slice(login.indexOf(":") + 1)
}

/** How an installed item comes into use. */
function ItemUsage({ item }: { item: StoreItem }) {
  if (item.state === "available") return null
  if (item.kind !== "agent") {
    return <StoreSection title="Use">
      <p className="mb-2 max-w-prose text-xs text-ink-muted">It does nothing until an agent names it in its file:</p>
      <CopyRow label="Line" text={`${item.kind}s: [${item.name}]`} copyLabel="Copy line" />
    </StoreSection>
  }
  return <StoreSection title="Use">
    <p className="max-w-prose break-words text-xs text-ink-muted">Choose it in the message box of a new thread.</p>
    {item.catalogue === OWN_CATALOGUE && <p className="mt-1 max-w-prose break-words text-xs text-ink-muted">
      It is your own, a file in <code className="font-mono text-[11px] text-ink">{OWN_AGENTS_FOLDER}</code>: change or delete it there.
    </p>}
  </StoreSection>
}
