/**
 * The user's zettelkasten: Markdown notes sorted into folders, written by agents and read by the user in the app.
 *
 * - Consumes: `ZK_ROOT` (default `~/zettelkasten`), read at every call
 * - Provides: list, search, read, save, edit, move, mark as read and delete notes; list, create, rename and delete folders; for the agent tools (`tools/zettelkasten.ts`) and the
 *   app's routes (`routes.ts`)
 *
 * Invariants:
 * - Folders are one level deep: a directory directly in the zettelkasten. A note beside them is unsorted, its `folder` is ""
 * - A note's name is its file name without `.md` and what `[[name]]` links to. It is unique across the folders and
 *   changes with neither title nor folder, so links survive both. Of files given the same name by hand only the first,
 *   unsorted ones before folders by name, is a note
 * - Files and folders the user named by hand count whatever their name, but for hidden ones and control characters; only a
 *   folder created here keeps to `NEW_FOLDER_NAME`. A file that cannot be read is left out and hides no other note
 * - A folder is found by its name whatever the case, so "Databases" never lies beside "databases"
 * - The header holds `title`, `summary`, `tags`, `created` (a date) and `unread: true` until the user opened the note, in
 *   the form Obsidian reads. The user and agents may edit, add or
 *   sync files directly: a file without a header is a note too, and header entries gigachad does not know are kept.
 *   Opening a note leaves the rest of its header as it is
 * - `edit` replaces a note only while it still has the content the caller read, so no change made to the file meanwhile is lost
 * - Images lie together in `imgs`, which is no folder of notes. A note names one as `imgs/<file>` whatever its own folder,
 *   so moving it breaks nothing; Obsidian resolves that from the vault's root too
 * - Changes run one after another within this process
 */
import { mkdir, readdir, readFile, rename, rm, rmdir, stat, utimes, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { isRecord, readIfPresent, writeAtomically } from "../json.ts";

/** Of a note or a folder on disk: no path, and nothing hidden. */
const NAME = /^[^./\p{Cc}][^/\p{Cc}]*$/u;
/** Narrower than `NAME`: a model's sentence must not become a folder. */
const NEW_FOLDER_NAME = /^[\p{L}\p{N}_][\p{L}\p{N}\p{M}_ .-]*$/u;
const NOTE_SUFFIX = ".md";
const HEADER = /^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/;
const UNREAD_LINE = /^unread:[ \t]*true[ \t]*(?:#.*)?\r?\n/m;
const MAX_NAME_LENGTH = 80;
const IMAGE_FOLDER = "imgs";
/** Needs no escaping in a Markdown link. */
const IMAGE_NAME = /^[a-z0-9][a-z0-9-]*\.png$/;
const TAG = /^[\p{L}\p{N}_][\p{L}\p{N}\p{M}_/-]*$/u;
/** Code, whose brackets are no links, or a note link with its target. The app draws links by the same rule (`noteLinks.ts`). */
const CODE_OR_LINK = /(^|\n)(`{3,}|~{3,})[\s\S]*?(?:\n\2|$(?![\s\S]))|(`+)(?!`)[\s\S]*?[^`]\3(?!`)|\[\[([^\]|\n]+)(?:\|[^\]\n]+)?\]\]/g;

export type NoteEntry = {
  name: string;
  folder: string;
  title: string;
  summary: string;
  tags: string[];
  /** The names its text links to, existing notes or not. */
  links: string[];
  /** The day it was written, "" when its header names none. */
  created: string;
  isUnread: boolean;
  updatedAt: string;
  /** The characters of its text without the header. */
  length: number;
};
/** `source` is the whole file as it is on disk, header included. */
export type Note = NoteEntry & { body: string; source: string };
export type NoteText = { title: string; summary: string; body: string };

export class ZettelkastenError extends Error {
  constructor(readonly code: "not_found" | "conflict" | "invalid", message: string) {
    super(message);
  }
}

/** "ZK" is short for zettelkasten, German for a box of linked notes. */
export const zettelkastenDir = (): string => process.env.ZK_ROOT || join(homedir(), "zettelkasten");

/** Every note, the last changed first. */
export async function listNotes(): Promise<NoteEntry[]> {
  return (await allNotes()).map(entryOf);
}

/** Every folder by name, the empty ones too. */
export async function listFolders(): Promise<string[]> {
  const entries = await entriesOf(zettelkastenDir());
  return entries.filter((entry) => entry.isDirectory() && NAME.test(entry.name) && entry.name !== IMAGE_FOLDER).map(({ name }) => name).sort((a, b) => a.localeCompare(b));
}

/** Whether a note can go into `name`: a folder there is, or a name a new one can get. */
export async function canBeFolder(name: string): Promise<boolean> {
  if ((await folderNamed(name)) !== undefined) return true;
  return isNewFolderName(name) && !(await isTakenByFile(name));
}

const isNewFolderName = (name: string): boolean => name.length <= MAX_NAME_LENGTH && NEW_FOLDER_NAME.test(name) && name.toLowerCase() !== IMAGE_FOLDER;

const isTakenByFile = async (name: string): Promise<boolean> =>
  (await entriesOf(zettelkastenDir())).some((entry) => entry.name === name && !entry.isDirectory());

/** The tags in a header entry or an answer: a list or a text separated by commas, with or without `#`; what cannot be a tag is left out. */
export function tagsIn(value: unknown): string[] {
  const parts = Array.isArray(value) ? value : typeof value === "string" ? value.split(",") : [];
  const tags = parts.map((part) => String(part).trim().replace(/^[\s#"'`*]+|[\s"'`*.]+$/g, "").replace(/\s+/g, "-").toLowerCase());
  return [...new Set(tags.filter((tag) => TAG.test(tag)))];
}

/**
 * The notes that match every term of `query`; terms are separated by spaces, matches in path, tags or title come first.
 *
 * - A term is a regular expression, whatever the case, so `|` is an "or" within it. One that is no valid expression is taken literally
 * - It is matched against `/folder/name #tag #tag`, title, summary and text as one, so `/databases` finds a folder and
 *   `#raft` a tag without a syntax of their own; a text that holds the same characters matches too
 */
export async function searchNotes(query: string): Promise<NoteEntry[]> {
  const terms = query.split(/\s+/).filter(Boolean).map(termPattern);
  const matchesAll = (text: string) => terms.every((term) => term.test(text));
  const headOf = ({ name, folder, title, tags }: Note) => [`${folder && `/${folder}`}/${name}`, ...tags.map((tag) => `#${tag}`)].join(" ") + `\n${title}`;
  const matches: Note[] = [];
  for (const note of await allNotes()) {
    if (matchesAll(`${headOf(note)}\n${note.summary}\n${note.body}`)) matches.push(note);
    // A slow expression holds up genai-host's other work for one note at a time, not for all of them.
    await new Promise((resume) => setImmediate(resume));
  }
  const isFirst = (note: Note) => matchesAll(headOf(note));
  return [...matches.filter(isFirst), ...matches.filter((note) => !isFirst(note))].map(entryOf);
}

function termPattern(term: string): RegExp {
  try {
    return new RegExp(term, "im");
  } catch {
    return new RegExp(RegExp.escape(term), "im");
  }
}

const entryOf = ({ body: _body, source: _source, ...entry }: Note): NoteEntry => entry;

export async function readNote(name: string): Promise<Note> {
  const note = await noteAt(name);
  if (note === undefined) throw new ZettelkastenError("not_found", `There is no note ${name}.`);
  return note;
}

/** Store a new note as unread and return its name, made from its title; a taken name gets a number. Its folder is created when it is missing. */
export function saveNote(text: NoteText, { folder = "", tags = [] }: { folder?: string; tags?: string[] } = {}): Promise<string> {
  return inOrder(async () => {
    const name = await freeName(text.title);
    const place = { name, folder: await ensureFolder(folder) };
    const created = new Date().toLocaleDateString("sv-SE");
    await writeNote(place, { title: text.title, summary: text.summary, ...(tags.length > 0 && { tags }), created, unread: true }, text.body);
    return name;
  });
}

/** Replace the whole file of a note, header included, with what the user wrote; `replaced` is its `source` as they read it. */
export function editNote(name: string, source: string, replaced: string): Promise<void> {
  return inOrder(async () => {
    const note = await readNote(name);
    if (note.source !== replaced) throw new ZettelkastenError("conflict", `The note ${name} was changed meanwhile.`);
    requireHeader(source);
    await writeAtomically(pathOf(note), `${source.trimEnd()}\n`);
  });
}

/** Note that the user opened the note, which does not count as a change of it. */
export function markRead(name: string): Promise<void> {
  return inOrder(async () => {
    const note = await readNote(name);
    const { header, body } = parse(note.source);
    if (header.unread !== true) return;
    const { unread: _unread, ...rest } = header;
    const head = HEADER.exec(note.source)![0];
    const readHead = head.replace(UNREAD_LINE, "");
    // Only that line goes, so comments and the form of other entries stay; a header with nothing else goes whole.
    if (readHead !== head && Object.keys(rest).length > 0) await writeAtomically(pathOf(note), readHead + note.source.slice(head.length));
    else await writeNote(note, rest, body);
    const changed = new Date(note.updatedAt);
    await utimes(pathOf(note), changed, changed);
  });
}

export function deleteNote(name: string): Promise<void> {
  return inOrder(async () => {
    await rm(pathOf(await readNote(name)));
  });
}

/** Put the note into `folder`, created when missing; "" makes it unsorted. */
export function moveNote(name: string, folder: string): Promise<void> {
  return inOrder(async () => {
    const note = await readNote(name);
    const target = { name, folder: await ensureFolder(folder) };
    if (target.folder === note.folder) return;
    if ((await readIfPresent(pathOf(target))) !== undefined) throw new ZettelkastenError("conflict", `${folder} already holds a file ${name}.`);
    await rename(pathOf(note), pathOf(target));
  });
}

export function createFolder(name: string): Promise<void> {
  return inOrder(async () => {
    if ((await folderNamed(name)) !== undefined) throw new ZettelkastenError("conflict", `There already is a folder ${name}.`);
    await ensureFolder(name);
  });
}

export function renameFolder(name: string, to: string): Promise<void> {
  return inOrder(async () => {
    const current = await existingFolder(name);
    await requireNewFolderName(to);
    const taken = await folderNamed(to);
    if (taken !== undefined && taken !== current) throw new ZettelkastenError("conflict", `There already is a folder ${taken}.`);
    await rename(join(zettelkastenDir(), current), join(zettelkastenDir(), to));
  });
}

/** Delete an empty folder; one that holds anything, a file gigachad does not show included, is a `conflict`. */
export function deleteFolder(name: string): Promise<void> {
  return inOrder(async () => {
    const current = await existingFolder(name);
    await rmdir(join(zettelkastenDir(), current)).catch((error: NodeJS.ErrnoException) => {
      if (error.code === "ENOTEMPTY" || error.code === "EEXIST") throw new ZettelkastenError("conflict", `The folder ${current} is not empty.`);
      throw error;
    });
  });
}

/** Store the PNG `data` (base64) as `name` and return the Markdown that shows it in any note. */
export async function saveImage(name: string, data: string): Promise<{ reference: string }> {
  const path = imagePath(name);
  await mkdir(join(zettelkastenDir(), IMAGE_FOLDER), { recursive: true });
  await writeFile(path, Buffer.from(data, "base64"), { flag: "wx" }).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "EEXIST") throw new ZettelkastenError("conflict", `There already is an image ${name}.`);
    throw error;
  });
  return { reference: `![](${IMAGE_FOLDER}/${name})` };
}

/** The image `name` as base64. */
export async function readImage(name: string): Promise<{ data: string }> {
  const content = await readFile(imagePath(name)).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") throw new ZettelkastenError("not_found", `There is no image ${name}.`);
    throw error;
  });
  return { data: content.toString("base64") };
}

function imagePath(name: string): string {
  if (!IMAGE_NAME.test(name)) throw new ZettelkastenError("invalid", `"${name}" cannot name an image.`);
  return join(zettelkastenDir(), IMAGE_FOLDER, name);
}

let lastChange: Promise<unknown> = Promise.resolve();

function inOrder<T>(change: () => Promise<T>): Promise<T> {
  const result = lastChange.then(change);
  lastChange = result.catch(() => undefined);
  return result;
}

/** Where a note lies. */
type Place = { name: string; folder: string };

const pathOf = ({ name, folder }: Place): string => join(zettelkastenDir(), folder, `${name}${NOTE_SUFFIX}`);

const entriesOf = (directory: string) =>
  readdir(directory, { withFileTypes: true }).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return [];
    throw error;
  });

async function requireNewFolderName(name: string): Promise<void> {
  if (await isTakenByFile(name)) throw new ZettelkastenError("conflict", `There already is a file ${name}.`);
  if (!isNewFolderName(name)) throw new ZettelkastenError("invalid", `"${name}" cannot name a folder: use letters, digits, spaces, "-", "_" and ".".`);
}

const folderNamed = async (name: string): Promise<string | undefined> =>
  (await listFolders()).find((folder) => folder.toLowerCase() === name.toLowerCase());

async function existingFolder(name: string): Promise<string> {
  const folder = await folderNamed(name);
  if (folder === undefined) throw new ZettelkastenError("not_found", `There is no folder ${name}.`);
  return folder;
}

/** The folder `name` as it is written on disk, created when missing; "" for the unsorted notes. */
async function ensureFolder(name: string): Promise<string> {
  if (name === "") return "";
  const existing = await folderNamed(name);
  if (existing !== undefined) return existing;
  await requireNewFolderName(name);
  await mkdir(join(zettelkastenDir(), name), { recursive: true });
  return name;
}

/** The place of every note by its name. */
async function places(): Promise<Map<string, Place>> {
  const found = new Map<string, Place>();
  for (const folder of ["", ...(await listFolders())]) {
    for (const entry of await entriesOf(join(zettelkastenDir(), folder))) {
      const name = entry.name.slice(0, -NOTE_SUFFIX.length);
      const isNote = !entry.isDirectory() && entry.name.endsWith(NOTE_SUFFIX) && NAME.test(name);
      if (isNote && !found.has(name)) found.set(name, { name, folder });
    }
  }
  return found;
}

async function allNotes(): Promise<Note[]> {
  const notes = await Promise.all([...(await places()).values()].map(noteIn));
  return notes.filter((note) => note !== undefined).sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
}

/** The note `name`; undefined when there is none. */
async function noteAt(name: string): Promise<Note | undefined> {
  const place = (await places()).get(name);
  return place && noteIn(place);
}

/** The note at `place`; undefined for one deleted meanwhile or that cannot be read. */
async function noteIn(place: Place): Promise<Note | undefined> {
  const source = await readIfPresent(pathOf(place)).catch((error: NodeJS.ErrnoException) => {
    // A link to a directory is simply no note.
    if (error.code !== "EISDIR") console.error(`the zettelkasten note ${pathOf(place)} cannot be read:`, error.message);
    return undefined;
  });
  if (source === undefined) return undefined;
  const { header, body } = parse(source);
  const textOf = (value: unknown) => (typeof value === "string" ? value : "");
  return {
    ...place,
    title: textOf(header.title) || place.name,
    summary: textOf(header.summary),
    tags: tagsIn(header.tags),
    links: linksIn(body),
    created: textOf(header.created),
    isUnread: header.unread === true,
    updatedAt: await changedAt(place),
    length: body.length,
    body,
    source,
  };
}

const linksIn = (body: string): string[] =>
  [...new Set([...body.matchAll(CODE_OR_LINK)].flatMap((match) => match[4]?.trim() || []))];

/** When the file last changed; the epoch for one deleted meanwhile. */
const changedAt = (place: Place): Promise<string> =>
  stat(pathOf(place)).then(({ mtime }) => mtime.toISOString(), () => new Date(0).toISOString());

function parse(source: string): { header: Record<string, unknown>; body: string } {
  const match = HEADER.exec(source);
  if (!match) return { header: {}, body: source.trim() };
  const asText = { header: {}, body: source.trim() };
  try {
    const header: unknown = Bun.YAML.parse(match[1]!) ?? {};
    // Text between two rules is no header.
    return isRecord(header) ? { header, body: source.slice(match[0].length).trim() } : asText;
  } catch {
    // A header broken by hand stays visible as text instead of hiding the note.
    return asText;
  }
}

/** Refuse a header that is no YAML mapping: it would show as text and cost the note its title and tags. */
function requireHeader(source: string): void {
  const match = HEADER.exec(source);
  if (!match) return;
  let header: unknown;
  try {
    header = Bun.YAML.parse(match[1]!);
  } catch (error) {
    throw new ZettelkastenError("invalid", `The header is not valid YAML: ${error instanceof Error ? error.message : String(error)}`);
  }
  if (header !== null && (typeof header !== "object" || Array.isArray(header))) {
    throw new ZettelkastenError("invalid", "The header must hold `name: value` lines.");
  }
}

async function writeNote(place: Place, header: Record<string, unknown>, body: string): Promise<void> {
  const head = Object.keys(header).length === 0 ? "" : `---\n${Bun.YAML.stringify(header, null, 2).trim()}\n---\n\n`;
  await writeAtomically(pathOf(place), `${head}${body.trim()}\n`);
}

async function freeName(title: string): Promise<string> {
  const words = title.toLowerCase().match(/[\p{L}\p{M}\p{N}]+/gu) ?? ["note"];
  const taken = await places();
  const base = words.join("-").slice(0, MAX_NAME_LENGTH).replace(/-+$/, "");
  for (let number = 1; ; number++) {
    const name = number === 1 ? base : `${base}-${number}`;
    if (!taken.has(name)) return name;
  }
}
