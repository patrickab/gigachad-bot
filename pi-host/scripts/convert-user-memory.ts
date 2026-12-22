/**
 * One-time conversion of the old user memories `<root>/user/<stem>.json` into user_memory topics.
 * Run once after landing and delete afterwards: `bun pi-host/scripts/convert-user-memory.ts [--root <dir>]`.
 *
 * - Root defaults like the library's: MEMORY_STORE_ROOT (`~` expanded), else `~/.pi/memory_store`
 * - Writes only through memory-store's `editTopics` (actor `conversion`); the old .json files stay untouched
 * - `<stem>.json` becomes top-level topic `<stem>` (descriptor = description, facts in file order, retired ones skipped)
 * - Idempotent: a topic that exists already is skipped, so a second run changes nothing
 * - Prints one line per old memory; exits 1 when any conversion failed
 */
import { readdir, readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { editTopics, topicTree, type TopicEdit } from "memory-store/user-memory";

const ACTOR = "conversion";
const OLD_MEMORY_SUFFIX = ".json";

type OldFact = { text: string; retired?: unknown };
type OldMemory = { description: string; facts: OldFact[] };
type Outcome = { line: string; isFailure: boolean };

function expandHome(path: string): string {
  if (path === "~") return homedir();
  if (path.startsWith("~/")) return join(homedir(), path.slice(2));
  return path;
}

function defaultRoot(): string {
  const configuredRoot = process.env.MEMORY_STORE_ROOT;
  return configuredRoot ? expandHome(configuredRoot) : join(homedir(), ".pi", "memory_store");
}

function parseOldMemory(content: string): OldMemory {
  const parsed = JSON.parse(content) as Partial<OldMemory> | null;
  const isOldMemory = typeof parsed?.description === "string" && Array.isArray(parsed.facts);
  if (!isOldMemory) throw new Error('expected {"description": string, "facts": [...]}');
  return parsed as OldMemory;
}

function conversionEdits(stem: string, memory: OldMemory): TopicEdit[] {
  const why = `converted from ${stem}${OLD_MEMORY_SUFFIX}`;
  const activeFacts = memory.facts.filter((fact) => !fact.retired);
  return [
    { op: "create", topic: stem, descriptor: memory.description },
    ...activeFacts.map((fact): TopicEdit => ({ op: "add", topic: stem, text: fact.text, why })),
  ];
}

async function convertMemory(stem: string, file: string, root: string, existingTopics: Set<string>): Promise<Outcome> {
  if (existingTopics.has(stem)) return { line: `${stem}: skipped, topic exists already`, isFailure: false };

  let edits: TopicEdit[];
  try {
    edits = conversionEdits(stem, parseOldMemory(await readFile(file, "utf8")));
  } catch (error) {
    return { line: `${stem}: failed, ${file} is unreadable: ${(error as Error).message}`, isFailure: true };
  }

  const results = await editTopics(edits, { root, actor: ACTOR });
  const failure = results.find((result) => !result.ok);
  if (failure && !failure.ok) return { line: `${stem}: failed, ${failure.code}: ${failure.message}`, isFailure: true };
  return { line: `${stem}: converted with ${edits.length - 1} facts`, isFailure: false };
}

async function oldMemoryStems(root: string): Promise<string[]> {
  const entries = await readdir(join(root, "user"), { withFileTypes: true }).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return [];
    throw error;
  });
  return entries
    .filter((entry) => entry.isFile() && entry.name.endsWith(OLD_MEMORY_SUFFIX))
    .map((entry) => entry.name.slice(0, -OLD_MEMORY_SUFFIX.length))
    .sort();
}

async function main(): Promise<number> {
  const { values } = parseArgs({ options: { root: { type: "string" } } });
  const root = values.root !== undefined ? expandHome(values.root) : defaultRoot();

  const existingTopics = new Set((await topicTree(undefined, { root })).map((node) => node.path));
  const stems = await oldMemoryStems(root);
  if (stems.length === 0) console.log(`no old memories in ${join(root, "user")}`);

  let isAnyFailure = false;
  for (const stem of stems) {
    const outcome = await convertMemory(stem, join(root, "user", `${stem}${OLD_MEMORY_SUFFIX}`), root, existingTopics);
    console.log(outcome.line);
    isAnyFailure ||= outcome.isFailure;
  }
  return isAnyFailure ? 1 : 0;
}

if (import.meta.main) process.exit(await main());
