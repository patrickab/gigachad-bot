// Which folder and tags a new zettelkasten note gets: what the cheap model is asked, and how its answer is read.
// - It sees every folder with the titles in it and the tags in use, so it follows how the user sorts
// - Sorting is a convenience: a failure or an unusable answer leaves the note unsorted, it never costs the note
import { canBeFolder, listFolders, listNotes, tagsIn, type NoteEntry, type NoteText } from "./store.ts";

/** Enough titles to tell what a folder is about. */
const MAX_TITLES = 12;
const MAX_KNOWN_TAGS = 80;
const MAX_TAGS = 3;

export type Sorting = { folder: string; tags: string[] };

/** The tags for `note` and its folder, an existing or a new one: `named` when the user named one, "" when `ask` gave none. */
export async function sortNote(note: NoteText, named: string, ask: (request: string) => Promise<string>): Promise<Sorting> {
  try {
    const [folders, notes] = await Promise.all([listFolders(), listNotes()]);
    const answer = await ask(sortRequest(note, folders, notes));
    const folder = named || (await folderIn(answer));
    if (folder === undefined) console.error("a zettelkasten note stays unsorted, the answer names no usable folder:", answer.slice(0, 100));
    return { folder: folder ?? "", tags: tagsIn(labelled(answer, "tags")).slice(0, MAX_TAGS) };
  } catch (error) {
    console.error("a zettelkasten note was not sorted:", error instanceof Error ? error.message : String(error));
    return { folder: named, tags: [] };
  }
}

function sortRequest(note: NoteText, folders: readonly string[], notes: readonly NoteEntry[]): string {
  const titlesIn = (folder: string) => notes.filter((entry) => entry.folder === folder).slice(0, MAX_TITLES).map(({ title }) => title);
  const listed = folders.map((folder) => `- ${folder}${titlesIn(folder).length > 0 ? ` (${titlesIn(folder).join("; ")})` : ""}`);
  return `Sort a note into a folder of the user's zettelkasten and tag it.

A folder is a broad category that will hold many notes. Folders, with the notes in them:
${listed.join("\n") || "none yet"}

A tag connects notes across folders, by a concept they share. Tags in use: ${knownTags(notes).join(", ") || "none yet"}

The note: ${note.title}
${note.summary}

- Folder: take the existing one that fits. Only when none does, name a new one: a broad field of one or two words, lower case, joined by "-", e.g. "machine-learning"
- Tags: one to ${MAX_TAGS}, those in use where they fit. A new one is a concept other notes will share, lower case, neither the folder nor the note's own title

Answer with two lines:
Folder: <name>
Tags: <tag>, <tag>`;
}

/** The tags of `notes`, the most used first. */
function knownTags(notes: readonly NoteEntry[]): string[] {
  const uses = new Map<string, number>();
  for (const tag of notes.flatMap(({ tags }) => tags)) uses.set(tag, (uses.get(tag) ?? 0) + 1);
  return [...uses].sort(([, a], [, b]) => b - a).slice(0, MAX_KNOWN_TAGS).map(([tag]) => tag);
}

/** What follows the last `label:` on its line. Small models explain themselves first. */
const labelled = (answer: string, label: string): string | undefined =>
  [...answer.matchAll(new RegExp(`${label}\\W*:(.+)`, "gi"))].at(-1)?.[1];

/** The folder an answer names, undefined when it names none a note can go into; one without the label is the whole answer beside the tags. */
async function folderIn(answer: string): Promise<string | undefined> {
  const name = (labelled(answer, "folder") ?? answer.replace(/^.*tags\W*:.*$/gim, "")).trim().replace(/^[-*\s"'`]+|[*"'`/.\s]+$/g, "");
  return (await canBeFolder(name)) ? name : undefined;
}
