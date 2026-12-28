// The harnesses a thread can run on, and starting and forking threads. A new thread's summary shows before its first read.
import { fetchHarnesses, forkThread, postThread, type NewThread } from "../api"
import { seedThreadSummary } from "./liveThread"
import { createResource } from "./resource"
import type { CheckpointId, Harness, ThreadSummary } from "./threadTypes"

/** Every harness and its models: feeds the model picker, `capabilities` gate optional controls. */
export const harnessesResource = createResource<Harness[]>((signal) => fetchHarnesses(signal))

/** Start a thread, registered to the current user. */
export async function createThread(thread: NewThread): Promise<ThreadSummary> {
  const summary = await postThread(thread)
  seedThreadSummary(summary)
  return summary
}

/** A new thread holding `threadId`'s transcript up to the checkpoint, registered to the current user. */
export async function forkListedThread(threadId: string, checkpointId: CheckpointId): Promise<ThreadSummary> {
  const summary = await forkThread(threadId, checkpointId)
  seedThreadSummary(summary)
  return summary
}
