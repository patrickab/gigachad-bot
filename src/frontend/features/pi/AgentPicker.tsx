// The agent in a composer's row: picked before a thread starts, named once it runs, with its issues.
// `Coding` stands for no agent and is always offered.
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
  /** Null: no agent. */
  agent: AgentChoice | null
  onChange: (agent: AgentChoice | null) => void
}

/** Hidden without host access, which agents need. */
export function AgentPicker(props: AgentPickerProps) {
  return useHostAccess() ? <AgentList {...props} /> : null
}

const CODING_KEY = ""
const agentKey = (agent: AgentChoice | null) => agent?.id ?? CODING_KEY

function AgentList({ agent: picked, onChange }: AgentPickerProps) {
  // Read on every mount: the owner edits agents outside the app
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

/** `Coding` as plain text, a chosen agent opens its issues; nothing while the thread has no name for either. */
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

/** Read anew on every opening; shows why a deleted or invalid agent cannot be read. */
function PresentIssues({ threadId }: { threadId: ThreadId }) {
  const { configuration, error, readAgain } = useThreadConfiguration(threadId)
  if (error) return <p role="alert" className="break-words text-xs text-danger">{describeError(error)}</p>
  if (!configuration) return <p className="text-xs text-ink-subtle">Loading…</p>
  if (configuration.issues.length === 0) return <p className="text-xs text-ink-subtle">No issues</p>
  return <AgentIssues issues={configuration.issues} onSignInChanged={readAgain} className="text-xs text-ink-muted" />
}
