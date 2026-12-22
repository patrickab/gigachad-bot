/**
 * The one-time move (contract threads-store, "The move"): fills the threads store from the retired engine and the Pi
 * engine, so a thread a Pi session continues keeps its id as an alias of that session (a moved thread) and every other
 * thread stays readable as a frozen thread.
 *
 * - Consumes: the retired engine through its read methods only (`RetiredEngineReads`; the command connects it with
 *   `harness-bridge/t3`, `GIGACHAD_T3_URL` and `GIGACHAD_T3_TOKEN_FILE`), the Pi engine (`connectPi`), `threadsStore.ts`
 * - Provides: `moveThreads` (logic over its two engines and the store) and the command `bun src/engine/moveThreads.ts`
 *
 * Rules:
 * - A thread moves when its `harnessSessionId` is a session Pi lists and no alias holds that session yet; of several
 *   threads naming one session the import copy (`harnessSessionId` equal to its own id) wins, else the first listed
 * - A new alias sets the Pi session's archive and pin marks to the old thread's; a known alias only takes the current title
 * - Every other thread is frozen with its whole transcript and every image it refers to (user content, tool results);
 *   an image the retired engine answers `not_found` for is left out, so it stays `not_found` when read from the store
 * - A known alias is never frozen, also when the retired engine or Pi no longer lists it
 *
 * Invariants:
 * - Re-runnable: a run with the same engines writes the same store and seeds no mark again
 * - Everything is read from both engines before the first write, so an unreachable engine leaves the store as it was
 * - Pi's marks are seeded before the aliases are recorded: a failed run seeds them again next time, never skips them
 * - Only this file of pi-host's runtime tree connects to the retired engine; nothing at runtime imports it
 */
import { readFile } from "node:fs/promises";
import {
  EngineError,
  type Cursor,
  type Engine,
  type ImageId,
  type Page,
  type SessionSummary,
  type TranscriptItem,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";
import { connectT3 } from "harness-bridge/t3";
import { stateDir } from "../auth.ts";
import { openThreadsStore, type FrozenHarness, type FrozenThread, type MovedThread, type ThreadsStore } from "./threadsStore.ts";

/** The retired engine's methods the move calls: reads only. */
export type RetiredEngineReads = Pick<Engine, "harnesses" | "list" | "transcript" | "image">;
/** The Pi engine's methods the move calls: its listing and the marks it seeds. */
export type PiEngineCalls = Pick<Engine, "harnesses" | "list" | "archive" | "pin">;

export type MoveResult = { moved: number; frozen: number };

type NewAlias = { thread: SessionSummary; piSession: SessionSummary };
type Aliases = ReadonlyMap<string, MovedThread>;

const LISTING_PAGE_SIZE = 200;
const TRANSCRIPT_PAGE_SIZE = 500;

/** Moves every thread of `retired` into `store`; resolves with the store's counts after the move. */
export async function moveThreads(retired: RetiredEngineReads, pi: PiEngineCalls, store: ThreadsStore): Promise<MoveResult> {
  const knownAliases: Aliases = new Map(Object.entries(await store.movedThreads()));
  const [retiredThreads, retiredHarnesses, piSessions, piHarnesses] = await Promise.all([
    allPages((cursor) => retired.list({ cursor, limit: LISTING_PAGE_SIZE })),
    retired.harnesses(),
    allPages((cursor) => pi.list({ cursor })),
    pi.harnesses(),
  ]);

  const newAliases = newlyMovedThreads(retiredThreads, piSessions, knownAliases);
  const newlyMovedIds = new Set<string>(newAliases.map((alias) => alias.thread.id));
  const isMoved = (thread: SessionSummary) => knownAliases.has(thread.id) || newlyMovedIds.has(thread.id);
  const frozenSummaries = retiredThreads.filter((thread) => !isMoved(thread));
  const frozenThreads = await readFrozenThreads(retired, frozenSummaries);
  const piHarnessIds = new Set<string>(piHarnesses.map((harness) => harness.id));
  const frozenHarnesses: FrozenHarness[] = retiredHarnesses
    .filter((harness) => !piHarnessIds.has(harness.id))
    .map(({ id, label }) => ({ id, label }));

  for (const { thread, piSession } of newAliases) await seedMarks(pi, thread, piSession);
  for (const [threadId, alias] of aliasesToRecord(retiredThreads, knownAliases, newAliases)) {
    await store.recordMovedThread(threadId, alias);
  }
  for (const frozenThread of frozenThreads) await store.writeFrozenThread(frozenThread);
  await store.writeFrozenIndex({ harnesses: frozenHarnesses, threads: frozenSummaries });

  const movedCount = Object.keys(await store.movedThreads()).length;
  return { moved: movedCount, frozen: frozenSummaries.length };
}

/** The threads not yet aliased whose Pi session Pi lists and no other thread took; import copies first. */
function newlyMovedThreads(
  threads: SessionSummary[],
  piSessions: SessionSummary[],
  knownAliases: Aliases,
): NewAlias[] {
  const piSessionsById = new Map(piSessions.map((session) => [session.id as string, session]));
  const takenPiSessions = new Set<string>([...knownAliases.values()].map((alias) => alias.piSession));
  const isImportCopy = (thread: SessionSummary) => thread.harnessSessionId === thread.id;
  const importCopiesFirst = [...threads].sort((first, second) => Number(isImportCopy(second)) - Number(isImportCopy(first)));
  const newAliases: NewAlias[] = [];
  for (const thread of importCopiesFirst) {
    const piSession = thread.harnessSessionId === undefined ? undefined : piSessionsById.get(thread.harnessSessionId);
    const isFree = piSession !== undefined && !knownAliases.has(thread.id) && !takenPiSessions.has(piSession.id);
    if (!isFree) continue;
    takenPiSessions.add(piSession.id);
    newAliases.push({ thread, piSession });
  }
  return newAliases;
}

/**
 * Each new alias, and each known one whose title the retired engine changed, with the thread's current title; unchanged
 * aliases are skipped since every record rewrites the whole moved file.
 */
function aliasesToRecord(
  retiredThreads: SessionSummary[],
  knownAliases: Aliases,
  newAliases: NewAlias[],
): [string, MovedThread][] {
  const refreshedAliases = retiredThreads.flatMap((thread): [string, MovedThread][] => {
    const known = knownAliases.get(thread.id);
    const isTitleChanged = known !== undefined && known.title !== thread.title;
    return isTitleChanged ? [[thread.id, { piSession: known.piSession, title: thread.title }]] : [];
  });
  const recordedAliases = newAliases.map(({ thread, piSession }): [string, MovedThread] => [
    thread.id,
    { piSession: piSession.id, title: thread.title },
  ]);
  return [...refreshedAliases, ...recordedAliases];
}

/** Pi's archive and pin marks of a newly aliased session start as the old thread's. */
async function seedMarks(pi: PiEngineCalls, thread: SessionSummary, piSession: SessionSummary): Promise<void> {
  if (piSession.archived !== thread.archived) await pi.archive(piSession.id, thread.archived);
  if (piSession.pinned !== thread.pinned) await pi.pin(piSession.id, thread.pinned);
}

async function readFrozenThreads(retired: RetiredEngineReads, summaries: SessionSummary[]): Promise<FrozenThread[]> {
  const frozenThreads: FrozenThread[] = [];
  for (const summary of summaries) {
    const transcript = await allPages((cursor) => retired.transcript(summary.id, { cursor, limit: TRANSCRIPT_PAGE_SIZE }));
    const images = await readImages(retired, imagesOf(transcript));
    frozenThreads.push({ summary, transcript, images });
  }
  return frozenThreads;
}

/** Every image a transcript refers to: images in user messages and in tool results. */
function imagesOf(transcript: TranscriptItem[]): Set<ImageId> {
  const images = new Set<ImageId>();
  for (const item of transcript) {
    if (item.type === "user") {
      for (const part of item.content) if (part.type === "image") images.add(part.image.id);
    }
    if (item.type === "tool_result") {
      for (const image of item.images ?? []) images.add(image.id);
    }
  }
  return images;
}

async function readImages(retired: RetiredEngineReads, images: Set<ImageId>): Promise<Map<ImageId, Uint8Array>> {
  const bytesByImage = new Map<ImageId, Uint8Array>();
  for (const image of images) {
    try {
      bytesByImage.set(image, await retired.image(image));
    } catch (error) {
      const isGone = error instanceof EngineError && error.code === "not_found";
      if (!isGone) throw error;
    }
  }
  return bytesByImage;
}

async function allPages<Item>(readPage: (cursor?: Cursor) => Promise<Page<Item>>): Promise<Item[]> {
  const items: Item[] = [];
  let cursor: Cursor | undefined;
  do {
    const page = await readPage(cursor);
    items.push(...page.items);
    cursor = page.nextCursor ?? undefined;
  } while (cursor !== undefined);
  return items;
}

async function connectRetiredEngine(): Promise<Engine> {
  const url = process.env.GIGACHAD_T3_URL ?? "http://127.0.0.1:8310";
  const tokenPath = process.env.GIGACHAD_T3_TOKEN_FILE ?? `${stateDir}/t3-engine.token`;
  const token = (await readFile(tokenPath, "utf8")).trim();
  return connectT3({ url, token });
}

async function main(): Promise<void> {
  const retired = await connectRetiredEngine();
  try {
    const pi = await connectPi();
    try {
      const { moved, frozen } = await moveThreads(retired, pi, openThreadsStore());
      console.log(`Moved threads: ${moved}. Frozen threads: ${frozen}.`);
    } finally {
      await pi.close();
    }
  } finally {
    await retired.close();
  }
}

if (import.meta.main) {
  try {
    await main();
  } catch (error) {
    console.error(`The move of the threads failed: ${error instanceof Error ? error.message : String(error)}`);
    process.exit(1);
  }
}
