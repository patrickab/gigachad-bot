// A factory agent (coder, orchestrator, reviewer, architect, scout, ...) as a page beside the tab in front.
"use client"

import { Bot } from "lucide-react"
import { showContent } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { navigateView } from "@/components/ui/snap-view/openViews"
import { LazyAgentPage } from "./LazyFactory"
import { AGENT_VIEW } from "./panel/agentWindow"

function agentParams(handle: string) {
  const role = handle.split(":")[0]
  return { path: handle, title: role.charAt(0).toUpperCase() + role.slice(1) }
}

/** The view's `path` is the agent's handle `<role>:<id>`. */
export const agentView = defineSnapView({
  ...AGENT_VIEW,
  noun: "agent",
  icon: Bot,
  useTitle: ({ title }) => title ?? "Agent",
  render: ({ id, path }) => <LazyAgentPage handle={path} onOpenAgent={(handle) => navigateView(id, agentParams(handle))} />,
  showsFile: false,
})

/** Shows the agent `handle` beside the tab in front. */
export function openAgent(handle: string) {
  showContent(agentView, agentParams(handle))
}
