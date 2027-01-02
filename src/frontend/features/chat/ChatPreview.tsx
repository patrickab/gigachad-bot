// Read-only preview of a chat in the picker: its last turns, read from its history file, or why they could not be read.
"use client"

import { useMemo } from "react"
import { PreviewControls, useReportPreview } from "@/components/ui/CommandPicker"
import { LoadFailure } from "@/components/ui/DocumentLoadState"
import { ConversationColumn, type ConversationTurn } from "@/features/conversation/ConversationColumn"
import { useLoaded } from "@/hooks/useLoaded"
import { loadChatHistory, type ChatListing } from "@/lib/client"
import { pairMessages, type Pair } from "@/lib/domain/pairs"
import { errorMessage } from "@/lib/utils"
import { ChatPairBody, pairLabel } from "./ChatPair"

const PREVIEW_TURNS = 6

interface PreviewTurn extends ConversationTurn { pair: Pair }

const previews = new Map<string, { updatedAt: string; pairs: Promise<Pair[]> }>()

function loadPreview({ historyFile, updatedAt }: Pick<ChatListing, "historyFile" | "updatedAt">): Promise<Pair[]> {
  const cached = previews.get(historyFile)
  if (cached?.updatedAt === updatedAt) return cached.pairs
  const pairs = loadChatHistory(historyFile).then((history) => pairMessages(history.messages).slice(-PREVIEW_TURNS))
  previews.set(historyFile, { updatedAt, pairs })
  pairs.catch(() => { if (previews.get(historyFile)?.pairs === pairs) previews.delete(historyFile) })
  return pairs
}

const loadPreviewOfKey = (key: string) => {
  const [historyFile, updatedAt] = key.split("\n")
  return loadPreview({ historyFile, updatedAt })
}

/** Read the previews of the first `count` chats ahead, while the browser idles. */
export function prefetchChatPreviews(chats: readonly ChatListing[], count = 8): () => void {
  const read = () => chats.slice(0, count).forEach((chat) => { void loadPreview(chat).catch(() => {}) })
  if (typeof requestIdleCallback === "undefined") {
    const timer = setTimeout(read, 0)
    return () => clearTimeout(timer)
  }
  const handle = requestIdleCallback(read)
  return () => cancelIdleCallback(handle)
}

export function ChatPreview({ chat }: { chat: ChatListing }) {
  const { value: pairs, error, reload } = useLoaded(`${chat.historyFile}\n${chat.updatedAt}`, loadPreviewOfKey)
  useReportPreview(Boolean(pairs))
  const turns = useMemo(() => (pairs ?? []).map((pair): PreviewTurn => ({ key: `pair-${pair.qaIndex}`, label: pairLabel(pair.user), live: false, pair })), [pairs])
  return <div className="relative flex h-full w-full flex-col overflow-hidden">
    {error ? <PreviewControls><LoadFailure message={errorMessage(error, "Could not load the preview")} onRetry={reload} /></PreviewControls> : null}
    {pairs && <ConversationColumn<PreviewTurn>
      key={chat.historyFile}
      turns={turns}
      renderPreview={() => null}
      renderBody={(turn) => <ChatPairBody user={turn.pair.user} assistant={turn.pair.assistant} globalIndex={turn.pair.globalIndex} qaIndex={turn.pair.qaIndex} isStreaming={false} />}
      readOnly
    />}
  </div>
}
