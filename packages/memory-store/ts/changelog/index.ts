/**
 * Library entry of the changelog plugin, published as `memory-store/changelog`: what each landing of a repository
 * changed, as an append-only log and as markdown (a `#` heading per day, a `##` heading per landing, newest first).
 * - The log is `<root>/<repository's store>/changelog.jsonl`; `renderChangelog` renders it for a reader
 * - `withLandings` adds landings to a committed changelog file's text. It never rebuilds the file from the log: a fresh
 *   clone or another machine has the file without the log
 * - A file without the plugin's marker is somebody's own: `withLandings` refuses it
 * - Texts come from models: `entryText` keeps one from breaking the headings or folding the entries below it
 * - Makes no model calls and knows no git: the caller (the factory's merge step) gives texts and commits
 */
import { join } from "node:path";
import { createMemoryStore, line, Log, MemoryStoreError, record, resolveRoot, splitPath, text, type StoreOptions } from "../plugin-kit.ts";

/** One landing: `title` its commit's title, `text` markdown (may be empty), `origin` what made it, for a reader. */
export type Landing = { title: string; text: string; origin: string };
/** A landing in the log, with the commit it landed as. */
export type LandedEntry = Landing & { commit: string };

/** The longest text taken: an entry is a few bullets with details folded. */
export const ENTRY_MAX_CHARS = 6000;
/** First line of a changelog file this plugin writes. */
const FILE_MARKER = "<!-- Written on every merge: do not edit by hand. -->";

const LANDING_RECORD = record("landing", {
  describe: "One landing of the repository",
  fields: {
    title: line({ required: true }),
    text: text(),
    origin: line(),
    commit: line({ required: true }),
  },
});

const FENCE = /^\s*(```|~~~)/;
/** Splits a line into its text (even parts) and its inline code (odd parts). */
const INLINE_CODE = /(`+[^`]+`+)/;

/**
 * A model's text as an entry's body, "" for one that is blank or longer than `ENTRY_MAX_CHARS`. Headings of the
 * levels the changelog uses become `###`; a code fence or `<details>` left open is closed;
 * an HTML comment, which left open hides all below it, shows as text. Code keeps its text.
 */
export function entryText(raw: string): string {
  const trimmed = raw.trim();
  if (trimmed.length > ENTRY_MAX_CHARS) return "";
  let openFence: string | null = null;
  let openDetails = 0;
  const lines = trimmed.split("\n").map((source) => {
    const fence = FENCE.exec(source)?.[1];
    if (fence !== undefined && (openFence === null || openFence === fence)) {
      openFence = openFence === null ? fence : null;
      return source;
    }
    if (openFence !== null) return source;
    const parts = source.split(INLINE_CODE);
    const prose = parts.filter((_part, index) => index % 2 === 0).join(" ");
    openDetails += (prose.match(/<details\b/g) ?? []).length - (prose.match(/<\/details>/g) ?? []).length;
    const shown = parts.map((part, index) => (index % 2 === 0 ? part.replaceAll("<!--", "&lt;!--") : part)).join("");
    return shown.replace(/^#{1,2}(?=\s)/, "###");
  });
  if (openFence !== null) lines.push(openFence);
  for (; openDetails > 0; openDetails--) lines.push("", "</details>");
  return lines.join("\n");
}

function section(landing: Landing, commit?: string): string {
  const source = [landing.origin, ...(commit === undefined ? [] : [`\`${commit.slice(0, 8)}\``])].filter((part) => part !== "").join(" · ");
  return [`## ${landing.title}`, ...(source === "" ? [] : [`*${source}*`]), ...(landing.text === "" ? [] : [landing.text])].join("\n\n");
}

/** The local calendar day of `at`, `YYYY-MM-DD`. */
function dayOf(at: Date): string {
  const pad = (part: number): string => String(part).padStart(2, "0");
  return `${at.getFullYear()}-${pad(at.getMonth() + 1)}-${pad(at.getDate())}`;
}

/**
 * `file` (a changelog file's text, null: none yet) with `landings` (oldest first) on top of the day `at`. Throws
 * `refused` for a file this plugin did not start.
 */
export function withLandings(file: string | null, landings: readonly Landing[], at = new Date()): string {
  const [marker, ...rest] = (file ?? FILE_MARKER).split("\n");
  if (marker?.trim() !== FILE_MARKER) throw new MemoryStoreError("refused", `the file does not start with ${FILE_MARKER}: it is not written by the changelog`);
  const earlier = rest.join("\n").trim();
  const dayHeading = `# ${dayOf(at)}`;
  const isSameDay = earlier === dayHeading || earlier.startsWith(`${dayHeading}\n`);
  const below = isSameDay ? earlier.slice(dayHeading.length).trim() : earlier;
  const sections = landings.toReversed().map((landing) => section(landing));
  return `${[FILE_MARKER, dayHeading, ...sections, ...(below === "" ? [] : [below])].join("\n\n")}\n`;
}

function changelogLog(store: string, options: StoreOptions): Log<typeof LANDING_RECORD.fields> {
  return new Log(LANDING_RECORD, join(resolveRoot(options.root), ...splitPath(store), "changelog.jsonl"), {});
}

/** Appends `entries` (oldest first) to the log of the repository's store, created when missing. */
export async function recordLandings(store: string, entries: readonly LandedEntry[], options: StoreOptions = {}): Promise<void> {
  if (entries.length === 0) return;
  await createMemoryStore(store, [], options);
  await changelogLog(store, options).appendWith(() => entries.map(({ title, text, origin, commit }) => ({ op: "add", data: { title, text, origin, commit } })), "factory");
}

/** The newest `limit` landings of the log as markdown; "" for a repository without any. */
export async function renderChangelog(store: string, limit: number, options: StoreOptions = {}): Promise<string> {
  const landings = (await changelogLog(store, options).state()).slice(-limit).toReversed();
  const blocks = landings.flatMap((landing, index) => {
    const day = dayOf(new Date(landing.at));
    const previous = landings[index - 1];
    const isNewDay = previous === undefined || dayOf(new Date(previous.at)) !== day;
    return [...(isNewDay ? [`# ${day}`] : []), section(landing, landing.commit)];
  });
  return blocks.join("\n\n");
}
