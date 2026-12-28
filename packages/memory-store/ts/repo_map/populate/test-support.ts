/**
 * Shared test helpers of populate: a fake `factory` and a fake `repomix` command, and the notes and overviews the fake
 * scouts write.
 *
 * - The calls played are `scouts.start`, which may answer a finished scout at once, `scouts.get`, the wait for one, and the
 *   listing of `scouts.start`, which names the param `answer`: the factory takes typed answers
 * - Both commands are played within the test's process (playCommand). They run as real processes in scout-rounds.test.ts
 *   (factory: start, wait, failing exit), measure.test.ts and pack.test.ts (repomix) and the full run of populate.test.ts
 * - A scout played in the test's process shares module state with the code under test, so a test about reading what
 *   another process wrote uses a script of its own (populate.test.ts, the full run)
 */
import { chmodSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { readRepository, repoStoreName, writeNote, writeOverview } from "../index.ts";
import { playCommand } from "../module-map/test-support.ts";

/** What `factory actions scouts.start --json` prints, as far as the scout engine reads it. */
export const START_LISTING = { params: { properties: { type: {}, task: {}, answer: {}, params: {} } } };

const FAKE_SCOUT = { role: "scout", id: "fake" };

/** The params of `scouts.start` as the fake command got them on stdin. */
export interface ScoutParams {
  type: string;
  task: string;
  /** The name of the contract its answer is asked by. */
  answer?: string;
  params: { repo: string; length?: string; writes?: string[] };
}

export interface FactoryCall {
  argv: string[];
  params: ScoutParams;
}

/** What the fake command prints as JSON, and its exit code. */
export interface FactoryReply {
  answer: unknown;
  exitCode: number;
}

/**
 * Play a `factory` command at `scriptPath` that answers each `scouts.start` with `replyToStart` and each `scouts.get`
 * with `replyToWait`; a rejected reply fails the call, and so does every wait without `replyToWait`. Listings are not told.
 */
export function playFactory(
  scriptPath: string,
  replyToStart: (call: FactoryCall) => Promise<FactoryReply>,
  replyToWait: (scoutId: string) => Promise<FactoryReply> = refuseWait,
): void {
  async function replyTo({ argv, params }: { argv: string[]; params: unknown }): Promise<FactoryReply> {
    if (argv[0] === "scouts.get") return replyToWait((params as { id: string }).id);
    return replyToStart({ argv, params: params as ScoutParams });
  }
  playCommand(scriptPath, async ({ args, stdin }) => {
    if (args[0] === "actions") return { stdout: JSON.stringify(START_LISTING), stderr: "", exitCode: 0 };
    const { answer, exitCode } = await replyTo({ argv: args, params: JSON.parse(stdin) });
    return { stdout: JSON.stringify(answer), stderr: "", exitCode };
  });
}

/** Play a `repomix` command at `scriptPath`: a token count tree of 100 tokens per file, or a pack of the files. */
export function playRepomix(scriptPath: string): void {
  playCommand(scriptPath, ({ args, stdin, directory }) => {
    const paths = stdin.split("\n").filter(Boolean);
    if (args.includes("--token-count-tree")) return { stdout: tokenCountTree(paths), stderr: "", exitCode: 0 };
    const files = paths.map((path) => `<file path="${path}">\n${readFileSync(join(directory, path), "utf8")}</file>\n`);
    writeFileSync(args[args.indexOf("--output") + 1]!, files.join(""));
    return { stdout: "", stderr: "", exitCode: 0 };
  });
}

function tokenCountTree(paths: string[]): string {
  return ["🔢 Token Count Tree:", "────────────────────", ...paths.map((path) => `├── ${path} (100 tokens)`)].join("\n");
}

async function refuseWait(scoutId: string): Promise<FactoryReply> {
  throw new Error(`no answer to a wait for scout ${scoutId}`);
}

export function writeExecutable(path: string, script: string): void {
  writeFileSync(path, script);
  chmodSync(path, 0o755);
}

/** The reply of a scout that ended in state done; `scoutChanges` replace parts of the scout. */
export function finishedScoutReply(scoutChanges: Record<string, unknown> = {}): FactoryReply {
  const scout = { id: crypto.randomUUID(), state: "done", error: null, interrupted: false, usage: null, report: null, ...scoutChanges };
  return { answer: { result: { scout, timedOut: false, joined: false } }, exitCode: 0 };
}

export function runningScoutReply(scoutId: string): FactoryReply {
  return finishedScoutReply({ id: scoutId, state: "running" });
}

/** The part files the task names, in order. */
export function partPathsOf(params: ScoutParams): string[] {
  return [...params.task.matchAll(/^- (\S*part-\d+\.txt)$/gm)].map((match) => match[1]!);
}

export function isRetry(params: ScoutParams): boolean {
  return partPathsOf(params)[0]!.includes("-retry/");
}

/** The [path, content hash] pairs of the header a notes scout reads in its first part file. */
export function hashedFilesOf(params: ScoutParams): [path: string, contentHash: string][] {
  const headerLines = readFileSync(partPathsOf(params)[0]!, "utf8").split("\n").slice(1);
  const hashLines = headerLines.slice(0, headerLines.findIndex((line) => !line.includes("\t")));
  return hashLines.map((line) => line.split("\t") as [string, string]);
}

/** Play a notes scout: a note for each file of its pack but the `omitted` ones. */
export async function writeScoutNotes(params: ScoutParams, omitted: ReadonlySet<string>): Promise<void> {
  for (const [path, contentHash] of hashedFilesOf(params)) {
    if (omitted.has(path)) continue;
    const content = { summary: `Fake note of ${path}`, description: "", consumes: [], provides: [] };
    await writeNote({ repositoryDir: params.params.repo, path, contentHash, author: FAKE_SCOUT, ...content });
  }
}

/** Play an overviews scout: a structured overview for each directory of `writes` but the `omitted` ones (the root as ""). */
export async function writeScoutOverviews(params: ScoutParams, omitted: ReadonlySet<string>): Promise<void> {
  for (const writesEntry of params.params.writes ?? []) {
    const directory = writesEntry === "." ? "" : writesEntry;
    if (!omitted.has(directory)) await writeScoutOverview(params.params.repo, directory, `Scout summary of '${directory}'`);
  }
}

/** Write the overview of `directory` as a fake scout, over whatever it has now. */
export async function writeScoutOverview(repositoryDir: string, directory: string, summary: string): Promise<void> {
  const store = await repoStoreName(repositoryDir);
  const { directories } = await readRepository(repositoryDir);
  const base = directories.find((view) => view.path === directory)?.overview?.version ?? null;
  const parts = { summary, description: "Written by the fake scout." };
  const result = await writeOverview({ store, repositoryDir, directory, base, author: FAKE_SCOUT, parts });
  if (!result.ok) throw new Error(`overview of "${directory}" refused`);
}

export function isCheckScout(params: ScoutParams): boolean {
  return params.task.startsWith("Check these");
}

/** The list the task opens with: pages to check, or folders to examine. */
export function listedItemsOf(params: ScoutParams): string[] {
  const [firstParagraph] = params.task.split("\n\n");
  return firstParagraph!.split("\n").filter((line) => line.startsWith("- ")).map((line) => line.slice("- ".length));
}

/** A check scout's verdict on a page it found nothing wrong with. */
export function holdingVerdict(path: string): Record<string, unknown> {
  return { path, verdict: "holds", errors: [], absolutes: [] };
}

/** What a scout that was asked for a typed answer leaves: a report without a JSON block, and `answer`. */
export function typedAnswer(answer: Record<string, unknown>): { report: string; answer: Record<string, unknown> } {
  return { report: "RESULT\nDone.", answer };
}

/** The report of a scout that was asked for a JSON block, holding `content`. */
export function blockReport(content: Record<string, unknown>): string {
  return ["```json", JSON.stringify(content), "```"].join("\n");
}
