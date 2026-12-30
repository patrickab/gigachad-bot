/** Test helpers: fake `factory` and `repomix` commands, played within the test's process, and what the fake scouts write. */
import { chmodSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { readRepository, repoStoreName, writeNote, writeOverview } from "../index.ts";
import { playCommand, type CommandResult } from "../module-map/test-support.ts";

const FAKE_SCOUT = { role: "scout", id: "fake" };

export interface ScoutParams {
  type: string;
  tier?: string;
  task: string;
  /** The name of the contract its answer is asked by. */
  answer?: string;
  params: { repo: string; length?: string; writes?: string[] };
}

export interface FactoryCall {
  argv: string[];
  params: ScoutParams;
}

export interface FactoryReply {
  answer: unknown;
  exitCode: number;
}

/**
 * Play a `factory` command at `scriptPath` that answers each `scouts.start` with `replyToStart` and each `scouts.get`
 * with `replyToWait`; a rejected reply fails the call, and so does every wait without `replyToWait`.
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
    const { answer, exitCode } = await replyTo({ argv: args, params: JSON.parse(stdin) });
    return { stdout: JSON.stringify(answer), stderr: "", exitCode };
  });
}

export function playRepomix(scriptPath: string): void {
  playCommand(scriptPath, answerRepomix);
}

/** One `repomix` call on the paths in `stdin`: prints their token count tree, or packs them into the `--output` file. */
export function answerRepomix({ args, stdin, directory }: { args: string[]; stdin: string; directory: string }): CommandResult {
  const paths = stdin.split("\n").filter(Boolean);
  if (args.includes("--token-count-tree")) return { stdout: tokenCountTree(paths), stderr: "", exitCode: 0 };
  const files = paths.map((path) => `<file path="${path}">\n${readFileSync(join(directory, path), "utf8")}</file>\n`);
  writeFileSync(args[args.indexOf("--output") + 1]!, files.join(""));
  return { stdout: "", stderr: "", exitCode: 0 };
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

/** `scoutChanges` replace parts of the finished scout. */
export function finishedScoutReply(scoutChanges: Record<string, unknown> = {}): FactoryReply {
  const scout = { id: crypto.randomUUID(), state: "done", error: null, interrupted: false, usage: null, report: null, ...scoutChanges };
  return { answer: { result: { scout, timedOut: false, joined: false } }, exitCode: 0 };
}

/** The finished scout `scoutId` with its report of `openReports`; rejects for a scout without one. */
export async function openScoutReply(
  openReports: Readonly<Record<string, string>> | undefined,
  scoutId: string,
): Promise<FactoryReply> {
  const report = openReports?.[scoutId];
  if (report === undefined) throw new Error(`scout ${scoutId} is not known`);
  return finishedScoutReply({ id: scoutId, report });
}

export function runningScoutReply(scoutId: string): FactoryReply {
  return finishedScoutReply({ id: scoutId, state: "running" });
}

export function partPathsOf(params: ScoutParams): string[] {
  return [...params.task.matchAll(/^- (\S*part-\d+\.txt)$/gm)].map((match) => match[1]!);
}

export function isRetry(params: ScoutParams): boolean {
  return partPathsOf(params)[0]!.includes("-retry/");
}

export function hashedFilesOf(params: ScoutParams): [path: string, contentHash: string][] {
  const headerLines = readFileSync(partPathsOf(params)[0]!, "utf8").split("\n").slice(1);
  const hashLines = headerLines.slice(0, headerLines.findIndex((line) => !line.includes("\t")));
  return hashLines.map((line) => line.split("\t") as [string, string]);
}

export async function writeScoutNotes(params: ScoutParams, omitted: ReadonlySet<string>): Promise<void> {
  for (const [path, contentHash] of hashedFilesOf(params)) {
    if (omitted.has(path)) continue;
    const content = { summary: `Fake note of ${path}`, description: "", consumes: [], provides: [] };
    await writeNote({ repositoryDir: params.params.repo, path, contentHash, author: FAKE_SCOUT, ...content });
  }
}

/** `omitted` names the root "". */
export async function writeScoutOverviews(params: ScoutParams, omitted: ReadonlySet<string>): Promise<void> {
  for (const writesEntry of params.params.writes ?? []) {
    const directory = writesEntry === "." ? "" : writesEntry;
    if (!omitted.has(directory)) await writeScoutOverview(params.params.repo, directory, `Scout summary of '${directory}'`);
  }
}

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

/** The list the task opens with. */
export function listedItemsOf(params: ScoutParams): string[] {
  const [firstParagraph] = params.task.split("\n\n");
  return firstParagraph!.split("\n").filter((line) => line.startsWith("- ")).map((line) => line.slice("- ".length));
}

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
