// The harness catalog as a shared resource, which React binds in `features/threads/threadLists.ts`, and starting and forking threads.
// - `createThread` and `forkListedThread` seed the new thread's live summary (`liveThread.ts`), so its first view shows its model
//   before its subscription read it
// - The session lists live in `sessionRows.ts` and show a new thread once its `threads_changed` frame arrives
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
