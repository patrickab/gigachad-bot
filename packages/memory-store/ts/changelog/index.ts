/**
 * The changelog of a repository: what each landing changed, as an append-only log and as the markdown of a committed
 * changelog file, newest first under a heading per day. Titles, texts and commits come from the caller.
 */
import { join } from "node:path";
import { createMemoryStore, line, Log, MemoryStoreError, record, resolveRoot, splitPath, text, type StoreOptions } from "../plugin-kit.ts";

/** One landing: `title` its commit's title, `text` markdown (may be empty), `origin` what made it, for a reader. */
export type Landing = { title: string; text: string; origin: string };
/** A landing in the log, with the commit it landed as. */
export type LandedEntry = Landing & { commit: string };

export const ENTRY_MAX_CHARS = 6000;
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
 * A model's text as an entry's body, "" when blank or longer than `ENTRY_MAX_CHARS`. Headings, comments and open
 * blocks outside code are defused so that they cannot break or hide the entries below.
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
 * `refused` for a file the changelog did not start.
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
