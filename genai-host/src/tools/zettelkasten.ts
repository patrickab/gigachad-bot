// The `zettelkasten_search` and `zettelkasten_write` tools of gigachad's MCP tool server: agents write
// notes the user reads later in the app (`zettelkasten/store.ts`).
// - Agents read and revise a note's file with their own file tools: `zettelkasten_search` answers its path as
//   `$ZK_ROOT/...`, which `extensions/zettelkasten.ts` resolves for them; it also marks what they changed as unread
// - `zettelkasten_write` writes new notes only and answers at once: the calling thread's model writes the note beside its conversation
//   (`deps.askAside`), so neither the chat nor the agent's context holds its text and the agent works on meanwhile
// - The cheap model tags a new note and sorts it into a folder (`zettelkasten/sortNote.ts`), unless the user named one
// - The thread shows a status line while it is written, then a UI-only part `{name, title, summary}` that opens the note; a
//   failure is an error notice, and the agent is told too, since it already said the note is on its way
// - A genai-host that restarts meanwhile loses the note. The notes being written stand in a state file, so the next start
//   clears their status lines, which the backend keeps, and tells the user and the agent (`reportLostNotes`)
import { join } from "node:path";
import type { SessionId } from "harness-bridge";
import type { Tool, ToolResult } from "harness-bridge/tools";
import { jsonFileRecord, type JsonFileFormat } from "../json.ts";
import { canBeFolder, listNotes, saveNote, searchNotes, zettelkastenDir } from "../zettelkasten/store.ts";
import { sortNote } from "../zettelkasten/sortNote.ts";
import { noteIn, writeRequest } from "../zettelkasten/writeRequest.ts";
import type { ToolDeps, ToolFactory } from "./deps.ts";
import { toolsStateDir } from "./process.ts";

const WRITE_TOOL = "zettelkasten_write";
const MAX_FAILURE_LENGTH = 300;
const ZETTELKASTEN = "the user's zettelkasten (\"zk\" for short), their collection of notes for reading up on topics later";

const refusal = (text: string): ToolResult => ({ text, isError: true });
const textOf = (value: unknown): string => (typeof value === "string" ? value.trim() : "");

type Writing = { session: SessionId; role: string; topic: string; focus: string; folder: string };

/** The notes being written, by the key of their status line. */
type Writes = Map<string, Pick<Writing, "session" | "topic">>;

const WRITES_FORMAT: JsonFileFormat<Writes> = {
  empty: () => new Map(),
  fromJson: (json, path) => {
    if (!Array.isArray(json)) throw new Error(`${path} must hold a list of [status key, note]`);
    return new Map(json as [string, Pick<Writing, "session" | "topic">][]);
  },
  toJson: (writes) => [...writes],
};

const reasonOf = (error: unknown): string => (error instanceof Error ? error.message : String(error));

/** Write and store the note; what failed once it was stored is the answer, "" for nothing. */
async function write(deps: ToolDeps, { session, role, topic, focus, folder }: Writing): Promise<string> {
  const others = (await listNotes()).map(({ name }) => name);
  const text = noteIn(await deps.askAside(session, writeRequest({ topic, focus, others })));
  if (text === undefined) throw new Error("the answer was no note");
  const name = await saveNote(text, await sortNote(text, folder, deps.askCheapModel));
  return deps
    .publishUiPart({ session, role, tool: WRITE_TOOL, at: new Date().toISOString(), content: { name, title: text.title, summary: text.summary } })
    .then(() => "", (error) => `was written as ${name}, but its link could not be shown (${reasonOf(error)})`);
}

export type ZettelkastenTools = {
  tools: Tool[];
  /** Clear the status lines of the notes an earlier genai-host did not finish, and tell the user and the agent. */
  reportLostNotes(): Promise<void>;
};

let productionTools: ZettelkastenTools | undefined;

export const zettelkastenTools: ToolFactory = (deps) => {
  productionTools = createZettelkastenTools(deps, join(toolsStateDir, "zettelkasten-writes.json"));
  return productionTools.tools;
};

/** `ZettelkastenTools.reportLostNotes` of the production tools; call it once the tool server runs. */
export async function reportLostNotes(): Promise<void> {
  await productionTools?.reportLostNotes();
}

/** The tools, with the notes being written kept in the file `writesPath`. */
export function createZettelkastenTools(deps: ToolDeps, writesPath: string): ZettelkastenTools {
  const writes = jsonFileRecord(writesPath, WRITES_FORMAT);
  /** The keys of this process's writes: every other one in the file is lost. */
  const ownKeys = new Set<string>();

  /** End a write: its status line goes, and `problem`, if any, reaches the user and the agent. */
  async function settle(statusKey: string, { session, topic }: Pick<Writing, "session" | "topic">, problem: string): Promise<void> {
    deps.status(session, statusKey, null);
    if (problem) {
      const line = `The zettelkasten note about "${topic}" ${problem}`.replace(/\s+/g, " ").slice(0, MAX_FAILURE_LENGTH);
      console.error(line);
      const [notice] = await Promise.allSettled([deps.notifyError(session, line), deps.wake(session, line)]);
      // Not delivered, e.g. while genai-host shuts down: the next start reports it.
      if (notice.status === "rejected") return;
    }
    await writes.change((current) => current.delete(statusKey));
  }

  async function writeInBackground(writing: Writing): Promise<void> {
    const { session, topic } = writing;
    const statusKey = `zettelkasten-${crypto.randomUUID()}`;
    ownKeys.add(statusKey);
    let problem: string;
    try {
      await writes.change((current) => current.set(statusKey, { session, topic }));
      deps.status(session, statusKey, `Writing note: ${topic}`);
      problem = await write(deps, writing);
    } catch (error) {
      problem = `was not written: ${reasonOf(error)}`;
    }
    await settle(statusKey, writing, problem);
  }

  async function reportLost(): Promise<void> {
    const lost = [...(await writes.value())].filter(([statusKey]) => !ownKeys.has(statusKey));
    for (const [statusKey, note] of lost) {
      await settle(statusKey, note, "was interrupted by a restart of gigachad and is probably not written. Look for it before writing it again.");
    }
  }

  const search: Tool = {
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
      // `extensions/zettelkasten.ts` expands the variable for file tools, with the engine's value: a preview's differs.
      const root = process.env.GIGACHAD_ZK_ABSOLUTE_PATHS ? zettelkastenDir() : "$ZK_ROOT";
      return { text: notes.map(({ name, folder }) => `${root}/${folder && `${folder}/`}${name}.md`).join("\n") };
    },
  };
  const writeNote: Tool = {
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
      writeInBackground({ session, role, topic, focus: textOf(input.focus), folder }).catch((error) => console.error("ending a zettelkasten write failed:", error));
      return { text: "The note is being written. The user gets a link to it in this thread." };
    },
  };
  return { tools: [search, writeNote], reportLostNotes: reportLost };
}
