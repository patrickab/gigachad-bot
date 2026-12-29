// The chat's context readout in the top bar: the last turn's tokens against the selected model's context window.
"use client"

import { TopBarExtra, useTopBarFit } from "@/components/ui/top-bar/TopBarFit"
import type { ChatStore } from "@/features/chat/chatStore"
import { useQuietResource } from "@/hooks/useResource"
import { useStore } from "@/hooks/useStore"
import { piCatalogResource } from "@/lib/client"
import { gatewayModelId } from "@/lib/models"
import { cn, formatCount, contextTone } from "@/lib/utils"

/** Reads like `12.3k | 1%`, tokens only when the context window is unknown; hidden before the first turn. */
export function ChatContextUsage({ chat, model }: { chat: ChatStore; model: string }) {
  const usage = useStore(chat, (state) => state.usage)
  const compact = useTopBarFit()?.right ?? false
  const catalog = useQuietResource(piCatalogResource)
  if (!usage.total_tokens) return null
  const gatewayId = gatewayModelId(model)
  const contextWindow = catalog?.providers.flatMap((provider) => provider.models).find((entry) => entry.id === gatewayId)?.context_window
  const percent = contextWindow ? (usage.total_tokens / contextWindow) * 100 : undefined
  const tokensText = formatCount(usage.total_tokens)
  const percentText = percent === undefined ? null : `${Math.round(percent)}%`
  const label = `Context ${tokensText} tokens${percentText ? `, ${percentText}` : ""}${contextWindow ? ` of ${formatCount(contextWindow)}` : ""}`
  // The tokens give way to the share where the bar is short of room
  return (
    <span data-context-usage aria-label={label} className={cn("inline-flex shrink-0 items-center whitespace-nowrap px-3 text-xs tabular-nums text-ink-muted", contextTone(usage.total_tokens))}>
      {percentText
        ? <><TopBarExtra collapsed={compact}>{`${tokensText} | `}</TopBarExtra>{percentText}</>
        : tokensText}
    </span>
  )
}
