/**
 * Guards a live preview, which shares the machine's Pi engine and so sees the owner's real threads: it can read them,
 * but change only the threads it created itself.
 */
import { EngineError, type Engine, type SessionId, type SessionSummary } from "harness-bridge";
import { readIfPresent, writeAtomically } from "../json.ts";

const FOREIGN_THREAD_MESSAGE =
  "This thread belongs to the running app: a preview can read it but not change it. Start a new thread to try something.";

// A method in neither list is refused on a foreign thread, so one added later is refused by default
const READ_METHODS: ReadonlySet<string> = new Set<keyof Engine>([
  "getSession", "transcript", "checkpoints", "contextUsage", "contextBreakdown", "pendingDialogs", "pendingMessages",
  "sessionUsage", "modelRequests", "resourceUsage", "sentTurn",
]);

const THREADLESS_METHODS: ReadonlySet<string> = new Set<keyof Engine>([
  "harnesses", "list", "search", "awaitTurn", "image",
]);

export type GuardedCall = {
  method: string;
  args: unknown[];
  engine: () => Promise<Engine>;
  run: () => Promise<unknown>;
};

export type OwnThreadsGuard = (call: GuardedCall) => Promise<unknown>;

export function createOwnThreadsGuard(path: string): OwnThreadsGuard {
  let pendingChange: Promise<void> = Promise.resolve();

  function changeRecord(update: (ids: Set<string>) => void): Promise<void> {
    const change = pendingChange.then(async () => {
      const ids = await readOwnThreads(path);
      update(ids);
      await writeAtomically(path, JSON.stringify([...ids], null, 2));
    });
    pendingChange = change.catch(() => undefined);
    return change;
  }

  async function recordAsOwn(created: unknown): Promise<unknown> {
    await changeRecord((ids) => ids.add((created as SessionSummary).id));
    return created;
  }

  async function forgetThread(thread: string): Promise<void> {
    try {
      await changeRecord((ids) => ids.delete(thread));
    } catch (error) {
      // Only logged: the thread is gone, so its stale id allows nothing
      console.error(`genai-host: forgetting the deleted own thread ${thread} failed: ${String(error)}`);
    }
  }

  return async ({ method, args, engine, run }) => {
    if (READ_METHODS.has(method) || THREADLESS_METHODS.has(method)) return run();

    const ownThreads = await readOwnThreads(path);
    if (method === "createSession") return recordAsOwn(await run());

    const isOwn =
      method === "answerDialog"
        ? await isDialogOfThreads(await engine(), args[0], ownThreads)
        : ownThreads.has(args[0] as string);
    if (!isOwn && method === "commands") return [];
    if (!isOwn) throw new EngineError("conflict", FOREIGN_THREAD_MESSAGE);

    const result = await run();
    if (method === "fork") return recordAsOwn(result);
    if (method === "deleteSession") await forgetThread(args[0] as string);
    return result;
  };
}

// A missing file lists no thread; an unreadable or malformed one refuses every change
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
