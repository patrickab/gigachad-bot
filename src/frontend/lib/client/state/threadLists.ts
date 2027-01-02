// The shared lists around agent threads (harnesses, open secret requests, decisions taken for the owner), and starting threads.
// A new thread's summary shows before its first read.
import { fetchHarnesses, fetchThreadSecrets, listDecided, postThread, type NewThread } from "../api"
import type { DecidedEntry } from "@/lib/domain/decisions"
import type { OpenSecretRequest } from "@/lib/domain/threads"
import { seedThreadSummary } from "./liveThread"
import { createResource, resourceFamily } from "./resource"
import type { Harness, ThreadSummary } from "./threadTypes"

/** Every harness and its models: feeds the model picker, `capabilities` gate optional controls. */
export const harnessesResource = createResource<Harness[]>((signal) => fetchHarnesses(signal))

/** The open secret requests by thread. Changes are announced by the thread socket's `onSecretsChanged`. */
export const threadSecretsResource = resourceFamily<OpenSecretRequest[]>((threadId, signal) => fetchThreadSecrets(threadId, signal))

/** The decisions taken for the owner by the session they were taken in, newest first. */
export const decidedResource = resourceFamily<DecidedEntry[]>((origin) => listDecided(origin))

/** Start a thread, registered to the current user. */
export async function createThread(thread: NewThread): Promise<ThreadSummary> {
  const summary = await postThread(thread)
  seedThreadSummary(summary)
  return summary
}
