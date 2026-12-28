/**
 * The `zettelkasten_search` and `zettelkasten_write` tools: agents find the user's notes, to work on with their own file
 * tools, and have the thread's model write new ones in the background. The thread links a finished note, and a note a stop
 * of genai-host interrupted is finished by the next start.
 */
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { EngineError, type SessionId } from "harness-bridge";
import type { ToolResult } from "harness-bridge/tools";
import { jsonFileRecord, type JsonFileFormat } from "../json.ts";
import { zettelkastenDir } from "../zettelkasten/noteFile.ts";
import { canBeFolder, listNotes, saveNote, searchNotes } from "../zettelkasten/store.ts";
import { sortNote } from "../zettelkasten/sortNote.ts";
import { noteIn, writeRequest } from "../zettelkasten/writeRequest.ts";
import { isConnectionRefused, threadPath } from "./backend.ts";
import type { AppThreadTool, ToolDeps, ToolFactory } from "./deps.ts";
import { toolsStateDir } from "./process.ts";

const WRITE_TOOL = "zettelkasten_write";
const MAX_FAILURE_LENGTH = 300;
const REACHABLE_CHECK_INTERVAL_MS = 1_000;
/** The engine also says `unavailable` for failures of its own, which must not be repeated without end. */
const MAX_UNAVAILABLE_ANSWERS = 3;
const LOST = "was interrupted by a restart of gigachad and is probably not written. Look for it before writing it again.";
const ZETTELKASTEN = "the user's zettelkasten (\"zk\" for short), their collection of notes for reading up on topics later";

const refusal = (text: string): ToolResult => ({ text, isError: true });
const textOf = (value: unknown): string => (typeof value === "string" ? value.trim() : "");

type StoredNote = { name: string; title: string; summary: string };

type Writing = {
  session: SessionId;
  role: string;
  topic: string;
  focus: string;
  folder: string;
  /** Set once the note's file lies in the zettelkasten: only its link is still to be shown. */
  stored?: StoredNote;
};

/** A write as the state file holds it. An older genai-host writes and reads `session` and `topic` only. */
type WriteEntry = Pick<Writing, "session" | "topic"> &
  Partial<Writing> & {
    /** Why the write failed, when the user could not be told yet. */
    problem?: string;
  };

/** The notes being written, by the key of their status line. */
type Writes = Map<string, WriteEntry>;

const WRITES_FORMAT: JsonFileFormat<Writes> = {
  empty: () => new Map(),
  fromJson: (json, path) => {
    if (!Array.isArray(json)) throw new Error(`${path} must hold a list of [status key, note]`);
    return new Map(json as [string, WriteEntry][]);
  },
  toJson: (writes) => [...writes],
};

const reasonOf = (error: unknown): string => (error instanceof Error ? error.message : String(error));

const isEngineUnavailable = (error: unknown): boolean => error instanceof EngineError && error.code === "unavailable";

const isRunnable = (entry: WriteEntry): entry is Writing => entry.role !== undefined;

export const zettelkastenTools: ToolFactory = (deps) => createZettelkastenTools(deps, join(toolsStateDir, "zettelkasten-writes.json"));

/** The tools, with the notes being written kept in the file `writesPath`. */
export function createZettelkastenTools(deps: ToolDeps, writesPath: string): AppThreadTool[] {
  const writes = jsonFileRecord(writesPath, WRITES_FORMAT);
  /** The keys of the writes this process works on: every other one in the file was interrupted. */
  const ownKeys = new Set<string>();
  let isInterrupted = false;

  /** End a write: its status line goes, and `problem`, if any, reaches the user and the agent. */
  async function settle(statusKey: string, entry: WriteEntry, problem: string): Promise<void> {
    const { session, topic } = entry;
    deps.status(session, statusKey, null);
    if (problem) {
      const line = `The zettelkasten note about "${topic}" ${problem}`.replace(/\s+/g, " ").slice(0, MAX_FAILURE_LENGTH);
      console.error(line);
      const [notice] = await Promise.allSettled([deps.notifyError(session, line), deps.wake(session, line)]);
      if (notice.status === "rejected") {
        // The next start reports it, without writing the note again.
        await writes.change((current) => current.set(statusKey, { ...entry, problem }));
        return;
      }
    }
    await writes.change((current) => current.delete(statusKey));
  }

  /** Whether engine and backend answer at all, whatever they say about the session. */
  async function isReachable(session: SessionId): Promise<boolean> {
    try {
      await deps.sessionWorkspace(session);
      await deps.requestBackend("GET", threadPath(session, "config"));
      return true;
    } catch (error) {
      return !isEngineUnavailable(error) && !isConnectionRefused(error);
    }
  }

  async function untilReachable(session: SessionId): Promise<void> {
    while (!(await isReachable(session))) {
      requireRunning();
      await delay(REACHABLE_CHECK_INTERVAL_MS);
    }
  }

  function requireRunning(): void {
    if (isInterrupted) throw new Error("genai-host is stopping");
  }

  async function askForNote({ session, topic, focus }: Writing): Promise<string> {
    const others = (await listNotes()).map(({ name }) => name);
    for (let unavailableAnswers = 1; ; unavailableAnswers++) {
      await untilReachable(session);
      try {
        return await deps.askAside(session, writeRequest({ topic, focus, others }));
      } catch (error) {
        if (!isEngineUnavailable(error) || unavailableAnswers === MAX_UNAVAILABLE_ANSWERS) throw error;
      }
    }
  }

  async function writeAndStore(writing: Writing): Promise<StoredNote> {
    const text = noteIn(await askForNote(writing));
    if (text === undefined) throw new Error("the answer was no note");
    const sorting = await sortNote(text, writing.folder, deps.askCheapModel);
    // A stop makes the sorting fail unnoticed: the next start writes the note again instead of leaving it unsorted.
    requireRunning();
    return { name: await saveNote(text, sorting), title: text.title, summary: text.summary };
  }

  async function showLink({ session, role }: Writing, stored: StoredNote): Promise<void> {
    await untilReachable(session);
    await deps.publishUiPart({ session, role, tool: WRITE_TOOL, at: new Date().toISOString(), content: stored });
  }

  /** Do what is left of a write and settle it; an interrupted one stays recorded as far as it got. */
  async function finish(statusKey: string, writing: Writing): Promise<void> {
    let { stored } = writing;
    let problem = "";
    try {
      if (stored === undefined) {
        await writes.change((current) => current.set(statusKey, writing));
        deps.status(writing.session, statusKey, `Writing note: ${writing.topic}`);
        stored = await writeAndStore(writing);
        await writes.change((current) => current.set(statusKey, { ...writing, stored }));
      }
      await showLink(writing, stored);
    } catch (error) {
      if (isInterrupted) return;
      const reason = reasonOf(error);
      problem = stored ? `was written as ${stored.name}, but its link could not be shown (${reason})` : `was not written: ${reason}`;
    }
    await settle(statusKey, writing, problem);
  }

  async function resume(statusKey: string, entry: WriteEntry): Promise<void> {
    if (entry.problem !== undefined) return settle(statusKey, entry, entry.problem);
    if (!isRunnable(entry)) return settle(statusKey, entry, LOST);
    return finish(statusKey, entry);
  }

  /** Work on a write that nobody waits for: what ends it wrongly is logged. */
  async function inBackground(statusKey: string, entry: WriteEntry): Promise<void> {
    ownKeys.add(statusKey);
    await resume(statusKey, entry).catch((error) => console.error("ending a zettelkasten write failed:", error));
  }

  async function resumeInterrupted(): Promise<void> {
    const interrupted = [...(await writes.value())].filter(([statusKey]) => !ownKeys.has(statusKey));
    await Promise.all(interrupted.map(([statusKey, entry]) => inBackground(statusKey, entry)));
  }

  deps.lifecycle.onStarted(resumeInterrupted);
  // From now on a write that fails counts as interrupted: it stays recorded for the next start
  deps.lifecycle.onClose(async () => {
    isInterrupted = true;
  });

  const search: AppThreadTool = {
    isForAppThreadsOnly: true,
    name: "zettelkasten_search",
    description:
      `Find notes in ${ZETTELKASTEN}. Returns their paths: pass them to your file tools as they are, to read and edit a note.`,
    inputSchema: {
      type: "object",
      properties: {
        query: {
          type: "string",
          description: "JavaScript regexes, case-insensitive, separated by spaces. All must match path, #tags or text: `#raft /databases` is tag and folder, `#raft|/databases` either. Omit to list every note",
        },
      },
      additionalProperties: false,
    },
    async call(input) {
      const query = textOf(input.query);
      const notes = query ? await searchNotes(query) : await listNotes();
      if (notes.length === 0) return { text: "No notes." };
      // The agents' file tools expand the variable with the engine's value: a preview's differs
      const root = process.env.GIGACHAD_ZK_ABSOLUTE_PATHS ? zettelkastenDir() : "$ZK_ROOT";
      return { text: notes.map(({ name, folder }) => `${root}/${folder && `${folder}/`}${name}.md`).join("\n") };
    },
  };
  const writeNote: AppThreadTool = {
    isForAppThreadsOnly: true,
    name: WRITE_TOOL,
    description:
      "STRICT: call this only when the user or another agent explicitly instructs you to write a note; never on your own initiative. " +
      `Writes a new note into ${ZETTELKASTEN}. You do not pass its text: it is written beside this conversation from everything you know ` +
      "here, while you go on. It cannot use tools, so research first what you do not know well enough. Look with zettelkasten_search " +
      "whether a note on the topic exists: edit that file instead. The user gets a link once it is done: do not repeat " +
      "the content in the chat, one short sentence is enough.",
    inputSchema: {
      type: "object",
      properties: {
        topic: { type: "string", description: "What the note is about, in a few words" },
        focus: { type: "string", description: "What the user wants to understand or asked to have in it, in their sense. Omit when they only named the topic" },
        folder: { type: "string", description: "Only when the user named the folder it belongs into. Omit otherwise: the note is sorted by itself" },
      },
      required: ["topic"],
      additionalProperties: false,
    },
    async call(input, { session, role }) {
      const topic = textOf(input.topic);
      if (!topic) return refusal("Pass a non-empty `topic`.");
      if ((await deps.sessionWorkspace(session)) === undefined) return refusal("Only a gigachad thread can write notes.");
      const folder = textOf(input.folder);
      if (folder && !(await canBeFolder(folder))) return refusal("`folder` is one folder name, without a path, and no file may have it.");
      void inBackground(`zettelkasten-${crypto.randomUUID()}`, { session, role, topic, focus: textOf(input.focus), folder });
      return { text: "The note is being written. The user gets a link to it in this thread." };
    },
  };
  return [search, writeNote];
}
