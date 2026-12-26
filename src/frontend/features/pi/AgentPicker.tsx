// The agent in a composer's row (contract thread-agents): picked before a thread starts (`AgentPicker`), named once it runs (`ThreadAgentLabel`).
// - `Coding` stands for no agent: no entry of the backend's list, always offered first, also while the list is unread or failed
// - The list is read again on every mount, as the owner edits agents outside the app. An agent's issues never block a pick
// - An issue that a sign-in settles offers it beside its text; the issues are read again after it
// - `ThreadAgentLabel` reads only the thread's summary, so a streamed delta does not re-render it. The issues of the running
//   thread are read when its popover opens; a deleted or invalid agent answers with the reason instead, the name stays
// - Used by `PiTab.tsx`; look and shape shared with `HostPicker.tsx`
"use client"

import { Check } from "lucide-react"
import { CommandPicker, type PickerGroup } from "@/components/ui/CommandPicker"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { useHostAccess } from "@/contexts/SettingsContext"
import { SignInControl } from "@/features/sign-in/SignInControl"
import { useThreadConfiguration, useThreadSelector } from "@/features/threads/useThread"
import { useResourceOnMount } from "@/hooks/useResource"
import { agentsResource, type LiveThreadState } from "@/lib/client"
import { CODING_AGENT_NAME, threadAgentName, type AgentChoice, type AgentIssue, type ThreadId } from "@/lib/domain/threads"
import { cn, describeError } from "@/lib/utils"
import { COMPOSER_PICKER_PANEL_CLASS, COMPOSER_PICKER_TRIGGER_CLASS } from "./HostPicker"

interface AgentPickerProps {
  /** Null: no agent, shown as `Coding`. */
  agent: AgentChoice | null
  onChange: (agent: AgentChoice | null) => void
}

/** Dropdown that picks the agent a new thread starts with; hidden without host access, which agents need. */
export function AgentPicker(props: AgentPickerProps) {
  return useHostAccess() ? <AgentList {...props} /> : null
}

const CODING_KEY = ""
const agentKey = (agent: AgentChoice | null) => agent?.id ?? CODING_KEY

function AgentList({ agent: picked, onChange }: AgentPickerProps) {
  const { value: agents, error, retry: readAgentsAgain } = useResourceOnMount(agentsResource)
  const name = picked?.name ?? CODING_AGENT_NAME
  const groups: PickerGroup<AgentChoice | null>[] = [{ key: "agents", items: [null, ...agents ?? []] }]
  return <CommandPicker
    triggerLabel={`Agent: ${name}`}
    triggerContent={<span className="max-w-32 truncate text-[13px]">{name}</span>}
    triggerClassName={COMPOSER_PICKER_TRIGGER_CLASS}
    label="Agent"
    placement="below"
    groups={groups}
    itemKey={agentKey}
    initialKey={agentKey(picked)}
    searchPlaceholder="Search agents…"
    searchText={(agent) => (agent ? `${agent.name} ${agent.description} ${agent.origin ?? ""}` : CODING_AGENT_NAME)}
    header={error === null ? undefined : `Could not list agents: ${error}`}
    renderItem={(agent) => <>
      <AgentRow agent={agent} onSignInChanged={readAgentsAgain} />
      {agentKey(agent) === agentKey(picked) && <Check aria-label="Chosen" className="h-3.5 w-3.5 shrink-0 text-ink-muted" />}
    </>}
    onPick={(agent) => {
      onChange(agent)
      return true
    }}
    panelClassName={COMPOSER_PICKER_PANEL_CLASS}
  />
}

function AgentRow({ agent, onSignInChanged }: { agent: AgentChoice | null; onSignInChanged: () => void }) {
  if (!agent) return <span className="min-w-0 flex-1 truncate text-[13px] leading-5">{CODING_AGENT_NAME}</span>
  return <span className="min-w-0 flex-1">
    <span className="block truncate text-[13px] leading-5">{agent.name}{agent.origin && <span className="text-ink-faint"> ({agent.origin})</span>}</span>
    {agent.description && <span className="line-clamp-2 text-[10px] text-ink-faint">{agent.description}</span>}
    {agent.issues.length > 0 && <AgentIssues issues={agent.issues} onSignInChanged={onSignInChanged} className="mt-0.5 text-[10px]" />}
  </span>
}

function AgentIssues({ issues, onSignInChanged, className }: { issues: AgentIssue[]; onSignInChanged: () => void; className?: string }) {
  return <span className={cn("block", className)}>
    {issues.map((issue, index) => <span key={index} className="flex items-center gap-1">
      <span className="min-w-0 break-words">{issue.text}</span>
      {issue.kind === "sign_in" && <SignInControl login={issue.login} compact onChanged={onSignInChanged} />}
    </span>)}
  </span>
}

const selectAgentName = ({ summary }: LiveThreadState) => summary && threadAgentName(summary)
const selectHasAgent = ({ summary }: LiveThreadState) => Boolean(summary?.agent)

/** Names the agent of a thread: `Coding` as plain text, a chosen one opens its present issues; nothing for a thread that has neither. */
export function ThreadAgentLabel({ threadId }: { threadId: ThreadId }) {
  const name = useThreadSelector(threadId, selectAgentName)
  const hasAgent = useThreadSelector(threadId, selectHasAgent)
  const popover = usePillPopover()
  if (name === null) return null
  if (!hasAgent) return <span className="flex h-8 shrink-0 items-center px-2 text-xs text-ink-muted">{name}</span>
  return <PillPopover
    popover={popover}
    triggerLabel={`Agent: ${name}`}
    triggerContent={<span className="max-w-32 truncate">{name}</span>}
    triggerClassName={COMPOSER_PICKER_TRIGGER_CLASS}
    label="Agent"
    portal="trigger"
    panelClassName="w-max max-w-[min(90vw,24rem)] p-3"
  >
    <PresentIssues threadId={threadId} />
  </PillPopover>
}

/** The issues the thread's agent has now, or why the agent can no longer be read; mounted per opening, so each reads again. */
function PresentIssues({ threadId }: { threadId: ThreadId }) {
  const { configuration, error, readAgain } = useThreadConfiguration(threadId)
  if (error) return <p role="alert" className="break-words text-xs text-danger">{describeError(error)}</p>
  if (!configuration) return <p className="text-xs text-ink-subtle">Loading…</p>
  if (configuration.issues.length === 0) return <p className="text-xs text-ink-subtle">No issues</p>
  return <AgentIssues issues={configuration.issues} onSignInChanged={readAgain} className="text-xs text-ink-muted" />
}
