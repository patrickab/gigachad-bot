/**
 * The user's zettelkasten: Markdown notes in folders one level deep, listed, searched, read and changed as files on disk.
 * Notes the user or an agent wrote or edited by hand count too, with or without a header.
 */
import { mkdir, readdir, readFile, rename, rm, rmdir, stat, utimes, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { isRecord, readIfPresent, writeAtomically } from "../json.ts";
import type { MatchAnswer, MatchRequest } from "./matchNotes.ts";
import { splitHeader, withoutUnreadMark, zettelkastenDir } from "./noteFile.ts";

/** Of a note or a folder on disk: no path, and nothing hidden. */
const NAME = /^[^./\p{Cc}][^/\p{Cc}]*$/u;
/** Narrower than `NAME`: a model's sentence must not become a folder. */
const NEW_FOLDER_NAME = /^[\p{L}\p{N}_][\p{L}\p{N}\p{M}_ .-]*$/u;
const NOTE_SUFFIX = ".md";
const MAX_NAME_LENGTH = 80;
const IMAGE_FOLDER = "imgs";
/** Needs no escaping in a Markdown link. */
const IMAGE_NAME = /^[a-z0-9][a-z0-9-]*\.png$/;
const TAG = /^[\p{L}\p{N}_][\p{L}\p{N}\p{M}_/-]*$/u;
/** Code, whose brackets are no links, or a note link with its target. */
const CODE_OR_LINK = /(^|\n)(`{3,}|~{3,})[\s\S]*?(?:\n\2|$(?![\s\S]))|(`+)(?!`)[\s\S]*?[^`]\3(?!`)|\[\[([^\]|\n]+)(?:\|[^\]\n]+)?\]\]/g;
const MATCH_NOTES = join(import.meta.dir, "matchNotes.ts");
const SEARCH_LIMIT_MS = 2_000;

export type NoteEntry = {
  /** Its file name without `.md`, unique across the folders, and what `[[name]]` links to. */
  name: string;
  /** "" for an unsorted note. */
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

/** The last changed first. */
export async function listNotes(): Promise<NoteEntry[]> {
  return (await allNotes()).map(entryOf);
}

/** Sorted by name, the empty ones too. */
export async function listFolders(): Promise<string[]> {
  const entries = await entriesOf(zettelkastenDir());
  return entries.filter((entry) => entry.isDirectory() && NAME.test(entry.name) && entry.name !== IMAGE_FOLDER).map(({ name }) => name).sort((a, b) => a.localeCompare(b));
}

/** Whether `name` is a folder or can become one. */
export async function canBeFolder(name: string): Promise<boolean> {
  if ((await folderNamed(name)) !== undefined) return true;
  return isNewFolderName(name) && !(await isTakenByFile(name));
}

const isNewFolderName = (name: string): boolean => name.length <= MAX_NAME_LENGTH && NEW_FOLDER_NAME.test(name) && name.toLowerCase() !== IMAGE_FOLDER;

const isTakenByFile = async (name: string): Promise<boolean> =>
  (await entriesOf(zettelkastenDir())).some((entry) => entry.name === name && !entry.isDirectory());

/** The tags in a list or a text separated by commas, with or without `#`; what cannot be a tag is left out. */
export function tagsIn(value: unknown): string[] {
  const parts = Array.isArray(value) ? value : typeof value === "string" ? value.split(",") : [];
  const tags = parts.map((part) => String(part).trim().replace(/^[\s#"'`*]+|[\s"'`*.]+$/g, "").replace(/\s+/g, "-").toLowerCase());
  return [...new Set(tags.filter((tag) => TAG.test(tag)))];
}

/**
 * The notes that match every term of `query`; terms are separated by spaces, matches in path, tags or title come first.
 *
 * - A term is a regular expression, whatever the case, so `|` is an "or" within it. One that is no valid expression is taken literally
 * - It is matched against `/folder/name #tag #tag`, title, summary and text as one, so `/databases` finds a folder and `#raft` a tag
 * - A search that takes too long is refused as `invalid`
 */
export async function searchNotes(query: string): Promise<NoteEntry[]> {
  const notes = await allNotes();
  const headOf = ({ name, folder, title, tags }: Note) => [`${folder && `/${folder}`}/${name}`, ...tags.map((tag) => `#${tag}`)].join(" ") + `\n${title}`;
  const matches = await matchInTime({
    terms: query.split(/\s+/).filter(Boolean),
    notes: notes.map((note) => ({ head: headOf(note), rest: `${note.summary}\n${note.body}` })),
  });
  return matches.map((index) => entryOf(notes[index]!));
}

/** Match in a process of its own: nothing but its end stops a regular expression that runs away, not even ending a worker. */
async function matchInTime(request: MatchRequest): Promise<number[]> {
  const child = Bun.spawn([process.execPath, MATCH_NOTES], {
    stdin: new Blob([JSON.stringify(request)]), stdout: "pipe", stderr: "inherit", timeout: SEARCH_LIMIT_MS, killSignal: "SIGKILL",
  });
  const [output, exitCode] = await Promise.all([new Response(child.stdout).text(), child.exited]);
  const isOutOfTime = child.signalCode === "SIGKILL";
  if (!isOutOfTime && exitCode !== 0) throw new Error(`matching the zettelkasten notes failed with exit code ${exitCode}`);
  const answer: MatchAnswer = isOutOfTime ? "runaway expression" : JSON.parse(output);
  if (answer === "runaway expression") {
    throw new ZettelkastenError("invalid", "The search takes too long. Simplify its regular expression, for example to one without a repetition inside a repetition.");
  }
  return answer;
}

const entryOf = ({ body: _body, source: _source, ...entry }: Note): NoteEntry => entry;

export async function readNote(name: string): Promise<Note> {
  const note = await noteAt(name);
  if (note === undefined) throw new ZettelkastenError("not_found", `There is no note ${name}.`);
  return note;
}

/** Store a new note as unread and return its name, made from its title. Its folder is created when it is missing. */
export function saveNote(text: NoteText, { folder = "", tags = [] }: { folder?: string; tags?: string[] } = {}): Promise<string> {
  return inOrder(async () => {
    const name = await freeName(text.title);
    const place = { name, folder: await ensureFolder(folder) };
    const created = new Date().toLocaleDateString("sv-SE");
    await writeNote(place, { title: text.title, summary: text.summary, ...(tags.length > 0 && { tags }), created, unread: true }, text.body);
    return name;
  });
}

/** Replace a note's whole file, header included; a `conflict` unless `replaced` is still its `source`. */
export function editNote(name: string, source: string, replaced: string): Promise<void> {
  return inOrder(async () => {
    const note = await readNote(name);
    if (note.source !== replaced) throw new ZettelkastenError("conflict", `The note ${name} was changed meanwhile.`);
    requireHeader(source);
    await writeAtomically(pathOf(note), `${source.trimEnd()}\n`);
  });
}

/** Mark the note as read by the user, which leaves its date of change. */
export function markRead(name: string): Promise<void> {
  return inOrder(async () => {
    const note = await readNote(name);
    const { header, body } = parse(note.source);
    if (header.unread !== true) return;
    const { unread: _unread, ...rest } = header;
    const readSource = withoutUnreadMark(note.source);
    // Only that line goes, so comments and the form of other entries stay; a header with nothing else goes whole.
    if (readSource !== note.source && Object.keys(rest).length > 0) await writeAtomically(pathOf(note), readSource);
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

/** The folder is created when it is missing; "" makes the note unsorted. */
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

/** Refuses a folder that holds anything, a file the app does not show included. */
export function deleteFolder(name: string): Promise<void> {
  return inOrder(async () => {
    const current = await existingFolder(name);
    await rmdir(join(zettelkastenDir(), current)).catch((error: NodeJS.ErrnoException) => {
      if (error.code === "ENOTEMPTY" || error.code === "EEXIST") throw new ZettelkastenError("conflict", `The folder ${current} is not empty.`);
      throw error;
    });
  });
}

/** Store a PNG (base64); `reference` is the Markdown that shows it in any note. */
export async function saveImage(name: string, data: string): Promise<{ reference: string }> {
  const path = imagePath(name);
  await mkdir(join(zettelkastenDir(), IMAGE_FOLDER), { recursive: true });
  await writeFile(path, Buffer.from(data, "base64"), { flag: "wx" }).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "EEXIST") throw new ZettelkastenError("conflict", `There already is an image ${name}.`);
    throw error;
  });
  return { reference: `![](${IMAGE_FOLDER}/${name})` };
}

/** `data` is base64. */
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

/** The folder `name` as it is written on disk, created when missing. */
async function ensureFolder(name: string): Promise<string> {
  if (name === "") return "";
  const existing = await folderNamed(name);
  if (existing !== undefined) return existing;
  await requireNewFolderName(name);
  await mkdir(join(zettelkastenDir(), name), { recursive: true });
  return name;
}

async function placesByName(): Promise<Map<string, Place>> {
  const found = new Map<string, Place>();
  // Files the user gave the same name: the first one counts, an unsorted one before those in folders.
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
  const notes = await Promise.all([...(await placesByName()).values()].map(noteIn));
  return notes.filter((note) => note !== undefined).sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
}

async function noteAt(name: string): Promise<Note | undefined> {
  const place = (await placesByName()).get(name);
  return place && noteIn(place);
}

/** Undefined for a note deleted meanwhile or that cannot be read. */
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

/** The epoch for a file deleted meanwhile. */
const changedAt = (place: Place): Promise<string> =>
  stat(pathOf(place)).then(({ mtime }) => mtime.toISOString(), () => new Date(0).toISOString());

function parse(source: string): { header: Record<string, unknown>; body: string } {
  const asText = { header: {}, body: source.trim() };
  const parts = splitHeader(source);
  if (!parts) return asText;
  try {
    const header: unknown = Bun.YAML.parse(parts.yaml) ?? {};
    // Text between two rules is no header.
    return isRecord(header) ? { header, body: parts.text.trim() } : asText;
  } catch {
    // A header broken by hand stays visible as text instead of hiding the note.
    return asText;
  }
}

/** Refuse a header that is no YAML mapping: it would show as text and cost the note its title and tags. */
function requireHeader(source: string): void {
  const parts = splitHeader(source);
  if (!parts) return;
  let header: unknown;
  try {
    header = Bun.YAML.parse(parts.yaml);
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
  const taken = await placesByName();
  const base = words.join("-").slice(0, MAX_NAME_LENGTH).replace(/-+$/, "");
  for (let number = 1; ; number++) {
    const name = number === 1 ? base : `${base}-${number}`;
    if (!taken.has(name)) return name;
  }
}
