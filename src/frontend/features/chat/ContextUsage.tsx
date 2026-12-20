// The chat's context readout in the top bar: the last turn's tokens against the selected model's context window.
"use client"

import { TopBarExtra, useTopBarFit } from "@/components/ui/TopBarFit"
import type { ChatStore } from "@/features/chat/chatStore"
import { useResource } from "@/hooks/useResource"
import { useStore } from "@/hooks/useStore"
import { piCatalogResource } from "@/lib/client"
import { gatewayModelId } from "@/lib/models"
import { cn } from "@/lib/utils"

export function compactTokens(tokens: number): string {
  return tokens >= 1000 ? `${(tokens / 1000).toFixed(1).replace(/\.0$/, "")}k` : String(tokens)
}

/** Context readout tone, by tokens not share: long contexts get slow, costly and forgetful whatever the window. Bold past 200k, yellow past 400k. */
export function contextTone(tokens: number | null): string {
  if (tokens === null || tokens <= 200_000) return ""
  return tokens <= 400_000 ? "font-semibold" : "font-semibold text-warning"
}

/** A chat's readout, `12.3k | 1%`: the last turn's tokens against the selected model's context window, tokens only when it is unknown. Hidden before the first turn. Styled like the model chip's label. */
export function ChatContextUsage({ chat, model }: { chat: ChatStore; model: string }) {
  const usage = useStore(chat, (state) => state.usage)
  const compact = useTopBarFit()?.right ?? false
  const catalog = useResource(null, piCatalogResource)
  if (!usage.total_tokens) return null
  const gatewayId = gatewayModelId(model)
  const contextWindow = catalog?.providers.flatMap((provider) => provider.models).find((entry) => entry.id === gatewayId)?.context_window
  const percent = contextWindow ? (usage.total_tokens / contextWindow) * 100 : undefined
  const tokensText = compactTokens(usage.total_tokens)
  const percentText = percent === undefined ? null : `${Math.round(percent)}%`
  const label = `Context ${tokensText} tokens${percentText ? `, ${percentText}` : ""}${contextWindow ? ` of ${compactTokens(contextWindow)}` : ""}`
  // The tokens give way to the share where the bar is short of room
  return (
    <span aria-label={label} className={cn("inline-flex shrink-0 items-center whitespace-nowrap px-3 text-xs tabular-nums text-ink-muted", contextTone(usage.total_tokens))}>
      {percentText
        ? <><TopBarExtra collapsed={compact}>{`${tokensText} | `}</TopBarExtra>{percentText}</>
        : tokensText}
    </span>
  )
}
