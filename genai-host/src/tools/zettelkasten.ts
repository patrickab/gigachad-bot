// The `zettelkasten_search`, `zettelkasten_read` and `zettelkasten_write` tools of gigachad's MCP tool server: agents write
// notes the user reads later in the app (`zettelkasten/store.ts`).
// - `zettelkasten_write` answers at once: the calling thread's model writes the note beside its conversation
//   (`deps.askAside`), so neither the chat nor the agent's context holds its text and the agent works on meanwhile
// - The cheap model tags a new note and sorts it into a folder (`zettelkasten/sortNote.ts`), unless the user named one
// - The thread shows a status line while it is written, then a UI-only part `{name, title}` that opens the note; a
//   failure is an error notice, and the agent is told too, since it already said the note is on its way
// - A genai-host that restarts meanwhile loses the note. The notes being written stand in a state file, so the next start
//   clears their status lines, which the backend keeps, and tells the user and the agent (`reportLostNotes`)
import { join } from "node:path";
import type { SessionId } from "harness-bridge";
import type { Tool, ToolResult } from "harness-bridge/tools";
import { jsonFileRecord, type JsonFileFormat } from "../json.ts";
import { canBeFolder, listNotes, moveNote, readNote, saveNote, searchNotes, ZettelkastenError, type Note, type NoteEntry } from "../zettelkasten/store.ts";
import { sortNote } from "../zettelkasten/sortNote.ts";
import { noteIn, writeRequest } from "../zettelkasten/writeRequest.ts";
import type { ToolDeps, ToolFactory } from "./deps.ts";
import { toolsStateDir } from "./process.ts";

const WRITE_TOOL = "zettelkasten_write";
const MAX_FAILURE_LENGTH = 300;
const ZETTELKASTEN = "the user's zettelkasten (\"zk\" for short), their collection of notes for reading up on topics later";

const refusal = (text: string): ToolResult => ({ text, isError: true });
const textOf = (value: unknown): string => (typeof value === "string" ? value.trim() : "");

const listed = (notes: readonly NoteEntry[]): string =>
  notes.map(({ name, folder, title, summary, tags }) => `- ${folder && `[${folder}] `}${name}: ${title}${summary && `. ${summary}`}${tags.map((tag) => ` #${tag}`).join("")}`).join("\n");

/** The note, or the refusal to answer with when there is none. */
async function existing(name: string): Promise<Note | ToolResult> {
  try {
    return await readNote(name);
  } catch (error) {
    if (error instanceof ZettelkastenError) return refusal(error.message);
    throw error;
  }
}

type Writing = { session: SessionId; role: string; topic: string; focus: string; folder: string; revised?: Note };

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
async function write(deps: ToolDeps, { session, role, topic, focus, folder, revised }: Writing): Promise<string> {
  const others = (await listNotes()).filter(({ name }) => name !== revised?.name);
  const text = noteIn(await deps.askAside(session, writeRequest({ topic, focus, revised, others })));
  if (text === undefined) throw new Error("the answer was no note");
  const sorting = revised ? { replaced: revised } : await sortNote(text, folder, deps.askCheapModel);
  const name = await saveNote(text, sorting);
  const problems: string[] = [];
  if (revised && folder) await moveNote(name, folder).catch((error) => problems.push(`could not be moved to ${folder} (${reasonOf(error)})`));
  await deps
    .publishUiPart({ session, role, tool: WRITE_TOOL, at: new Date().toISOString(), content: { name, title: text.title } })
    .catch((error) => problems.push(`its link could not be shown (${reasonOf(error)})`));
  return problems.length > 0 ? `was written as ${name}, but ${problems.join(" and ")}` : "";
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
    description: `Find notes in ${ZETTELKASTEN}. Returns each note's [folder], name, title, summary and #tags.`,
    inputSchema: {
      type: "object",
      properties: { query: { type: "string", description: "Words a note must all hold, #word for a tag; omit to list every note" } },
      additionalProperties: false,
    },
    async call(input) {
      const query = textOf(input.query);
      const notes = query ? await searchNotes(query) : await listNotes();
      return { text: notes.length > 0 ? listed(notes) : "No notes." };
    },
  };
  const read: Tool = {
    name: "zettelkasten_read",
    description: `Read a note of ${ZETTELKASTEN}.`,
    inputSchema: {
      type: "object",
      properties: { note: { type: "string", description: "Its name, from zettelkasten_search" } },
      required: ["note"],
      additionalProperties: false,
    },
    async call(input) {
      const note = await existing(textOf(input.note));
      return "text" in note ? note : { text: [`# ${note.title}`, note.summary, note.body].filter(Boolean).join("\n\n") };
    },
  };
  const writeNote: Tool = {
    name: WRITE_TOOL,
    description:
      "STRICT: call this only when the user or another agent explicitly instructs you to write a note; never on your own initiative. " +
      `Writes a note into ${ZETTELKASTEN}. You do not pass its text: it is written beside this conversation from everything you know ` +
      "here, while you go on. It cannot use tools, so research first what you do not know well enough. Look with zettelkasten_search " +
      "whether a note on the topic exists, and pass it as `note` to revise it. The user gets a link once it is done: do not repeat " +
      "the content in the chat, one short sentence is enough.",
    inputSchema: {
      type: "object",
      properties: {
        topic: { type: "string", description: "What the note is about, in a few words" },
        focus: { type: "string", description: "What the user wants to understand or asked to have in it, in their sense. Omit when they only named the topic" },
        note: { type: "string", description: "Name of the existing note to revise" },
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
      const name = textOf(input.note);
      const revised = name ? await existing(name) : undefined;
      if (revised && "text" in revised) return revised;
      writeInBackground({ session, role, topic, focus: textOf(input.focus), folder, revised }).catch((error) => console.error("ending a zettelkasten write failed:", error));
      return { text: "The note is being written. The user gets a link to it in this thread." };
    },
  };
  return { tools: [search, read, writeNote], reportLostNotes: reportLost };
}
