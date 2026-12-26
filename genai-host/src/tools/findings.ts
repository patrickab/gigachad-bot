/**
 * The `report_finding` tool of gigachad's MCP tool server: a chat reports what it noticed while working.
 *
 * - Consumes: the tool's text, schema and checks from `memory-store/report-finding`, storing and the answer from
 *   `memory-store/exploration`, both shared with the factory's agents; harness-bridge's rule for the default branch
 *   and its committed files; `../explainers.ts`, which has the factory explain what was reported
 * - Provides: `findingTools`, granted by role `coding`
 *
 * Invariants:
 * - The categories are the repository's `categories_findings` as committed on the default branch, else the defaults, and
 *   those of the chat's role file. Only that key of `factory.yaml` is checked: a mistake in another one is the factory's to refuse
 * - The listing never fails, which would take every tool of the server from the thread: categories that cannot be read
 *   are logged and the defaults shown
 * - A call is checked against what its session was last listed, kept across restarts: the committed categories may have
 *   changed since. Of the `LISTINGS_KEPT` sessions listed last; an older one, and one never listed, gets the current ones
 * - The finding's session is the engine session (the thread's id), set here and never taken from the agent
 * - The explainer is woken after the finding is stored; the answer neither waits for that nor fails by it
 */
import { basename, join } from "node:path";
import { defaultBranch, loadRole, readCommittedFile, type SessionId } from "harness-bridge";
import type { Tool, ToolListing } from "harness-bridge/tools";
import { reportAnswer, reportFinding, type ReportSource } from "memory-store/exploration";
import { repoStoreName } from "memory-store/repo-map";
import { checkedCategories, checkedReport, findingCategories, REPORT_FINDING_TOOL, reportFindingSpec, type FindingCategories } from "memory-store/report-finding";
import { ROLES_DIRECTORY } from "../engine/roleDefinition.ts";
import { wakeExplainer } from "../explainers.ts";
import { asRecord, jsonFileRecord, type JsonFileFormat } from "../json.ts";
import type { ToolDeps, ToolFactory } from "./deps.ts";
import { toolsStateDir } from "./process.ts";

const FACTORY_FILE = "factory.yaml";
const LISTINGS_KEPT = 1_000;
const NOT_A_REPOSITORY = "not a git repository";

export type FindingToolsOptions = {
  rolesDirectory: string;
  /** Keeps the categories each session was listed. */
  listingsPath: string;
  /** Has the explainer of the folder's repository look for waiting findings; never rejects. */
  wakeExplainer: (directory: string) => Promise<void>;
};

const DEFAULT_OPTIONS: FindingToolsOptions = {
  rolesDirectory: ROLES_DIRECTORY,
  listingsPath: join(toolsStateDir, "finding-categories.json"),
  wakeExplainer,
};

type Listings = Map<SessionId, FindingCategories>;

const LISTINGS_FORMAT: JsonFileFormat<Listings> = {
  empty: () => new Map(),
  fromJson: (json, path) => {
    if (!Array.isArray(json)) throw new Error(`${path} must hold a list of [session, categories]`);
    return new Map(json as [SessionId, FindingCategories][]);
  },
  toJson: (listings) => [...listings],
};

export const findingTools: ToolFactory = (deps) => createFindingTools(deps, DEFAULT_OPTIONS);

export function createFindingTools(deps: ToolDeps, options: FindingToolsOptions): Tool[] {
  const listings = jsonFileRecord(options.listingsPath, LISTINGS_FORMAT);

  async function categoriesToList(role: string, session: SessionId): Promise<FindingCategories> {
    try {
      const folder = await deps.sessionWorkspace(session);
      if (folder !== undefined) return await chatCategories(folder, role, options.rolesDirectory);
    } catch (error) {
      console.error(`genai-host: reading the finding categories of thread ${session} failed, it gets the defaults:`, error);
    }
    return findingCategories({ isFactoryAgent: false });
  }

  async function listingFor(role: string, session: SessionId | undefined): Promise<ToolListing> {
    if (session === undefined) return listingOf(findingCategories({ isFactoryAgent: false }));
    const categories = await categoriesToList(role, session);
    await listings
      .change((kept) => keepListing(kept, session, categories))
      .catch((error: unknown) => console.error(`genai-host: keeping the finding categories of thread ${session} failed:`, error));
    return listingOf(categories);
  }

  const reportFindingTool: Tool = {
    name: REPORT_FINDING_TOOL,
    ...listingOf(findingCategories({ isFactoryAgent: false })),
    listingFor,
    call: async (input, { session, role }) => {
      const folder = await deps.sessionWorkspace(session);
      if (folder === undefined) {
        return { text: "gigachad knows no folder of this session, so there is no repository to report a finding for.", isError: true };
      }
      const listed = (await listings.value()).get(session);
      const report = checkedReport(input, listed ?? (await chatCategories(folder, role, options.rolesDirectory)));

      const checkout = await checkoutOf(folder);
      const repository = checkout ? await repoStoreName(folder) : basename(folder);
      const source: ReportSource = { session, commit: checkout?.commit, by: role };
      const outcome = await reportFinding(repository, report, source);
      if (outcome.kind !== "dismissed") void options.wakeExplainer(folder);
      return { text: reportAnswer(outcome) };
    },
  };
  return [reportFindingTool];
}

function listingOf(categories: FindingCategories): ToolListing {
  const { description, parameters } = reportFindingSpec(categories);
  return { description, inputSchema: parameters as ToolListing["inputSchema"] };
}

/** Puts the listing of `session` last and drops the oldest beyond `LISTINGS_KEPT`. */
function keepListing(listings: Listings, session: SessionId, categories: FindingCategories): void {
  listings.delete(session);
  listings.set(session, categories);
  const [oldestSession] = listings.keys();
  if (listings.size > LISTINGS_KEPT && oldestSession !== undefined) listings.delete(oldestSession);
}

/** The categories of a chat of `role` in `folder`, as they are now. */
async function chatCategories(folder: string, role: string, rolesDirectory: string): Promise<FindingCategories> {
  const { categoriesFindingsAdditional } = await loadRole(join(rolesDirectory, `${role}.role.md`));
  const checkout = await checkoutOf(folder);
  const repository = checkout && (await committedCategories(checkout.root));
  return findingCategories({ repository, additional: categoriesFindingsAdditional, isFactoryAgent: false });
}

/** `categories_findings` of `factory.yaml` on the default branch; undefined without the branch, the file or the key. */
async function committedCategories(repositoryRoot: string): Promise<FindingCategories | undefined> {
  const tip = await defaultBranch(repositoryRoot);
  if (tip === null) return undefined;
  const text = await readCommittedFile(repositoryRoot, tip.commit, join(repositoryRoot, FACTORY_FILE));
  if (text === null) return undefined;
  const declared = asRecord(Bun.YAML.parse(text)).categories_findings;
  return declared === undefined ? undefined : checkedCategories(declared, `${FACTORY_FILE} on ${tip.branch}: categories_findings`);
}

/** The checkout holding `folder` and its HEAD (undefined before the first commit); undefined when `folder` is in no repository. */
async function checkoutOf(folder: string): Promise<{ root: string; commit: string | undefined } | undefined> {
  const topLevel = await git(folder, ["rev-parse", "--show-toplevel"]);
  if (topLevel.exitCode !== 0) {
    if (topLevel.stderr.includes(NOT_A_REPOSITORY)) return undefined;
    throw new Error(`git failed in ${folder}: ${topLevel.stderr}`);
  }
  const head = await git(folder, ["rev-parse", "--quiet", "--verify", "HEAD"]);
  return { root: topLevel.stdout, commit: head.exitCode === 0 ? head.stdout : undefined };
}

async function git(folder: string, args: string[]): Promise<{ exitCode: number; stdout: string; stderr: string }> {
  // `LC_ALL=C`: a folder outside any repository is told by git's message
  const child = Bun.spawn(["git", "-C", folder, ...args], { env: { ...process.env, LC_ALL: "C" }, stdout: "pipe", stderr: "pipe" });
  const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
  return { exitCode, stdout: stdout.trim(), stderr: stderr.trim() };
}
