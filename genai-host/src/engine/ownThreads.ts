/**
 * Own threads (contract own-threads): a live preview's genai-host shares the machine's Pi engine, so its thread ids are the
 * owner's real threads. This guard lets it change only the threads it created itself.
 *
 * - Consumes: the JSON array of thread ids in the file `GIGACHAD_OWN_THREADS_FILE` names (`index.ts` passes the path)
 * - Provides: `createOwnThreadsGuard`, around every engine call of the bridge (`index.ts`). The backend reads the file too
 *
 * Invariants:
 * - This process is the file's only writer; it is written whole by rename, and read again for every decision
 * - A missing file lists no thread; an unreadable or malformed one refuses every change
 * - A method is refused on a foreign thread unless `READ_METHODS` or `THREADLESS_METHODS` lists it, so one added later
 *   is refused by default
 * - A created or forked thread is recorded before its call answers
 */
import { EngineError, type Engine, type SessionId, type SessionSummary } from "harness-bridge";
import { readIfPresent, writeAtomically } from "../json.ts";

const FOREIGN_THREAD_MESSAGE =
  "This thread belongs to the running app: a preview can read it but not change it. Start a new thread to try something.";

/** Methods that only read the thread they name. */
const READ_METHODS: ReadonlySet<string> = new Set<keyof Engine>([
  "getSession", "transcript", "checkpoints", "contextUsage", "contextBreakdown", "pendingDialogs", "pendingMessages",
  "sessionUsage", "modelRequests", "resourceUsage", "sentTurn",
]);

/** Methods that name no thread and change none. */
const THREADLESS_METHODS: ReadonlySet<string> = new Set<keyof Engine>([
  "harnesses", "list", "search", "awaitTurn", "image",
]);

export type GuardedCall = {
  method: string;
  args: unknown[];
  engine: () => Promise<Engine>;
  /** Make the call; never run for a refused one. */
  run: () => Promise<unknown>;
};

/** Runs a call that may go through and records the threads it creates or deletes; refuses a change to a foreign thread. */
export type OwnThreadsGuard = (call: GuardedCall) => Promise<unknown>;

export function createOwnThreadsGuard(path: string): OwnThreadsGuard {
  let pendingChange: Promise<void> = Promise.resolve();

  /** Change the recorded ids, one change after another. */
  function changeRecord(update: (ids: Set<string>) => void): Promise<void> {
    const change = pendingChange.then(async () => {
      const ids = await readOwnThreads(path);
      update(ids);
      await writeAtomically(path, JSON.stringify([...ids], null, 2));
    });
    pendingChange = change.catch(() => undefined);
    return change;
  }

  /** The `created` session, once its thread is recorded as own. */
  async function recorded(created: unknown): Promise<unknown> {
    await changeRecord((ids) => ids.add((created as SessionSummary).id));
    return created;
  }

  /** Forget a deleted thread; a failure is only logged: the thread is gone, its stale id allows nothing. */
  async function forgetThread(thread: string): Promise<void> {
    try {
      await changeRecord((ids) => ids.delete(thread));
    } catch (error) {
      console.error(`genai-host: forgetting the deleted own thread ${thread} failed: ${String(error)}`);
    }
  }

  return async ({ method, args, engine, run }) => {
    if (READ_METHODS.has(method) || THREADLESS_METHODS.has(method)) return run();

    const ownThreads = await readOwnThreads(path);
    if (method === "createSession") return recorded(await run());

    const isOwn =
      method === "answerDialog"
        ? await isDialogOfThreads(await engine(), args[0], ownThreads)
        : ownThreads.has(args[0] as string);
    if (!isOwn && method === "commands") return [];
    if (!isOwn) throw new EngineError("conflict", FOREIGN_THREAD_MESSAGE);

    const result = await run();
    if (method === "fork") return recorded(result);
    if (method === "deleteSession") await forgetThread(args[0] as string);
    return result;
  };
}

/** The ids `path` lists, none when it is missing; an unreadable or malformed file rejects `conflict`. */
async function readOwnThreads(path: string): Promise<Set<string>> {
  let ids: unknown;
  try {
    ids = JSON.parse((await readIfPresent(path)) ?? "[]");
  } catch (error) {
    throw new EngineError("conflict", `The preview's own threads cannot be read from ${path}: ${String(error)}`);
  }
  const isIdList = Array.isArray(ids) && ids.every((id) => typeof id === "string");
  if (!isIdList) throw new EngineError("conflict", `The preview's own threads file ${path} is no JSON array of thread ids`);
  return new Set(ids as string[]);
}

/** Whether the dialog `requestId` is pending on one of `threads`; a thread the engine no longer has holds none. */
async function isDialogOfThreads(engine: Engine, requestId: unknown, threads: ReadonlySet<string>): Promise<boolean> {
  const dialogsOfThread = async (thread: string) => {
    try {
      return await engine.pendingDialogs(thread as SessionId);
    } catch (error) {
      if (error instanceof EngineError && error.code === "not_found") return [];
      throw error;
    }
  };
  const pendingDialogs = (await Promise.all([...threads].map(dialogsOfThread))).flat();
  return pendingDialogs.some((dialog) => dialog.requestId === requestId);
}
