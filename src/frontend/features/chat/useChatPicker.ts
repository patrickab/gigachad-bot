// Data of the chat picker: every chat of the login, and full-text search over them.
"use client"

import { useEffect, useState } from "react"
import { useDebouncedSearch } from "@/hooks/useDebouncedSearch"
import { listAllChats, searchChats, type ChatListing, type ChatSearchHit } from "@/lib/client"
import { errorMessage } from "@/lib/utils"

/** Longest query the backend searches for. */
const QUERY_MAX_LENGTH = 200
const MAX_FOUND_CHATS = 20

/** `chats` is null until they are read. */
export function useAllChats(): { chats: ChatListing[] | null; error: string } {
  const [state, setState] = useState<{ chats: ChatListing[] | null; error: string }>({ chats: null, error: "" })
  useEffect(() => {
    const controller = new AbortController()
    listAllChats(controller.signal).then(
      (chats) => { if (!controller.signal.aborted) setState({ chats, error: "" }) },
      (cause: unknown) => { if (!controller.signal.aborted) setState({ chats: [], error: errorMessage(cause, "Could not list chats") }) },
    )
    return () => controller.abort()
  }, [])
  return state
}

const searchChatHits = (query: string, signal: AbortSignal) => searchChats(query, MAX_FOUND_CHATS, signal)

/**
 * Content hits of `query`, searched once typing pauses; `hits` is null until they are read.
 * The answered `query` is the one searched for: trimmed and cut to the longest the backend takes.
 */
export function useChatSearch(query: string): { query: string; hits: ChatSearchHit[] | null; error: string } {
  const searchedQuery = query.trim().slice(0, QUERY_MAX_LENGTH)
  return { query: searchedQuery, ...useDebouncedSearch(searchedQuery, searchChatHits) }
}
