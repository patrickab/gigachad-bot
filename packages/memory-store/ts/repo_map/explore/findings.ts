/**
 * What every scout of an exploring run is told about findings, how its findings are read, where they are kept and which
 * are known already.
 *
 * - The rule texts decide what the exploration records: every finder gets FINDING_RULES and FINDINGS_FORM, a judge IMPACT_RULES
 * - MAP_RULES goes to every scout of the workflow, decoupling and judge passes, not to a checking scout, which corrects pages
 * - The options named in the texts and the check of an entry come from the exploration plugin's record, so they cannot
 *   differ. The record takes any category and no area: that a scout's finding has one of the listed categories and an area
 *   is checked here
 * - A finder says what is wrong, never what to change: the judge weighs gain and complexity
 * - An exploration lies below the map's store as a memory_store of its own; one name is one exploration, continued by every run
 * - A finder is pointed to a file of the known findings of all explorations, written once per pass into the run's work
 *   directory; one exploration that cannot be read fails the run
 * - Consumes `memory-store/exploration` (the plugin boundary forbids a relative import) and ts/scouting/report-block.ts;
 *   provides its texts and readers to ts/checks and to the exploring passes
 */
import { readdir } from "node:fs/promises";
import { join } from "node:path";
import {
  evidencePlace, EXPLORATION_CATEGORIES, findingProposal, IMPACTS, readFindings, startExploration, type Finding, type FindingProposal,
} from "memory-store/exploration";
import { MemoryStoreError, splitPath } from "../../plugin-kit.ts";
import { listAt } from "../scouting/report-block.ts";
import type { ResolvedStore } from "../store.ts";

const EXPLORATIONS_DIRECTORY = "explorations";
const KNOWN_FINDINGS_FILE = "known-findings.txt";

export const EXPLORATION_GOAL =
  "A highly efficient and effective codebase that is extendable and survives the test of time: first runtime speed and memory, second a clean, lean, extensible architecture.";

export const EXPLORATION_YARDSTICK = [
  "A finding is worth recording when the running code shows the problem and the gain of the change outweighs the complexity it adds.",
  "For structure: a feature is declared once, and API, UI and agent tools follow from that declaration; the models to measure against are the plugins of memory-store and the adapters of harness-bridge.",
  "For separation of concerns: each file and folder has one purpose that one line of the module map can state, owns its state and rules, and is used only through its public interface, so that a reader finds the place of a change from the map without opening neighbouring folders.",
].join(" ");

const IMPACT_MEANINGS: Record<(typeof IMPACTS)[number], string> = {
  critical: "data loss, a security hole, or a bottleneck that slows the whole system",
  high: "a clear gain in a frequently used path, one abstraction that replaces several copies, or a separation that lets a frequently changed part be understood and changed on its own",
  medium: "a real but local gain at little added complexity",
};

export const IMPACT_RULES: readonly string[] = [
  "Impact, as the evidence shows it, not the worst case one can imagine:",
  ...IMPACTS.map((impact) => `- \`${impact}\`: ${IMPACT_MEANINGS[impact]}`),
  "- Low impact is not recorded. Between two impacts take the lower one",
];

const CATEGORY_MEANINGS: Record<(typeof EXPLORATION_CATEGORIES)[number], string> = {
  bug: "the code does something other than what its callers or users rely on: lost or wrong data, a race, a swallowed error, an unhandled input that really occurs",
  security: "someone reaches data or actions they should not: a missing check, an injection, an exposed secret. Name the secret's place, never quote its value",
  performance:
    "time or memory spent without need: work repeated per item, request or render, reads of everything for a part, sequential waits that could run together, data kept that grows without bound",
  structure:
    "one piece of knowledge kept in several places, a missing abstraction or one that costs more than it hides, or mixed concerns: a file or folder with several unrelated purposes, one concern spread over several folders, state or rules with more than one owner, a dependency that points the wrong way or reaches past a folder's public interface",
  "map error":
    "a page of the repository's map that you may not correct says something the source contradicts. What you correct yourself is no finding, nor is a wrong docstring or README",
};

export const FINDING_RULES: readonly string[] = [
  "## Findings to record",
  "",
  `Goal: ${EXPLORATION_GOAL}`,
  "",
  `Yardstick: ${EXPLORATION_YARDSTICK}`,
  "",
  "Categories, and what to look for:",
  ...EXPLORATION_CATEGORIES.map((category) => `- \`${category}\`: ${CATEGORY_MEANINGS[category]}`),
  "",
  ...IMPACT_RULES,
  "",
  "Before you record one:",
  "- Prove it from code that executes: name the path from its trigger (a request, a user's action, a job, a start) to the line that goes wrong, and quote the lines",
  "  - Docstrings, comments, READMEs and pages of the map only point to code, they prove nothing",
  "  - Look for what would refute it: a guard in a caller, a cache, a lock, a limit on the size, a comment that gives the reason",
  "- For structure the proof is the code on each side: name the files, quote the lines, and name a usual change that has to touch them all",
  "- For performance say how often the path runs and what the cost grows with. State a number only when you measured it or counted it in the source",
  "- Search the whole repository for the same problem and for a place that solves it already",
  "  - Name the file of an existing solution in `problem`",
  "  - The same problem in several places is one finding: `evidence` lists them all, the clearest first",
  "- Say what is wrong and whom it costs what, not how to change it: the judge weighs what a change gains and adds",
  "- `area` is the deepest directory of the repository that holds all code concerned, written as its path (`.` for the root), so that findings of one part get the same word",
  "",
  "A decoupling finding is one of category `structure` about a line to draw or restore between parts. It names:",
  "- in `problem`: the concerns that are mixed, and the usual change that has to touch both sides",
  "- in `evidence`: the lines on each side",
  "- in `boundary`: for each side the deepest folder that holds that side's files, at least two different ones. When one folder is to be split, the folders its parts would live in",
  "",
  "Not a finding:",
  "- Taste and style: naming, formatting, comments, the order of code, a library or pattern you would prefer",
  "- Low impact: a gain nobody would notice, a tidier version of code that works and rarely changes",
  "- Speculation: something that could go wrong, without a path in this repository that leads there",
  "- An abstraction for a need the repository does not have yet, or copies that only look alike and change for different reasons",
  "- A split that only makes files smaller, adds a layer that merely passes calls on, or separates things that always change together: `git log` of the files shows whether they do",
  "- A missing test, missing documentation or an open to-do by itself",
  "",
  "A few proven findings are worth more than many guesses, and none is a valid result: every one is checked against the source by a judge.",
  "",
];

/** Overrules the scout's standing prompt, for scouts that only read the map. */
export const MAP_RULES: readonly string[] = [
  "## Two of your standing instructions do not hold here",
  "",
  "- They tell you to write or confirm the note of every file you read. Here you must not: write and confirm nothing in the map",
  "  - Never call `map_write`, also when a page is missing, stale or wrong: an unchecked rewrite would make a checked page unchecked",
  "- They call current overviews and header comments reliable. Here they only point to code:",
  "  - Notes, overviews, docstrings, comments and READMEs tell you where to look and prove nothing, neither for a finding nor against it",
  "  - Proof is what executes or is enforced: code, configuration, database schema, build and service files",
  "",
];

const EXAMPLE_FINDING: Omit<FindingProposal, "boundary"> = {
  title: "Listing threads reads every transcript whole to show its title",
  category: "performance",
  impact: "high",
  area: "src/threads",
  problem:
    "GET /threads calls listThreads, which runs `await readFile(transcript)` for every thread (src/threads/list.ts:42) and uses only the first line. The sidebar requests it on every focus; the cost grows with the size of all transcripts.",
  evidence: [
    { file: "src/threads/list.ts", line: 42 },
    { command: "wc -c data/threads/*.jsonl | tail -1", output: "48210334 total" },
  ],
};

const EXAMPLE_DECOUPLING_FINDING: FindingProposal = {
  title: "The rules for renaming a project live in its route as well as in the project store",
  category: "structure",
  impact: "medium",
  area: "src",
  problem:
    "Request handling and the project's rules are mixed: renameProject checks the name and rewrites the index itself (src/routes/projects.ts:88, `await writeIndex(projects)`), while src/projects/store.ts:31 holds the same check for creating one. A new rule for names has to change both.",
  evidence: [
    { file: "src/routes/projects.ts", line: 88 },
    { file: "src/projects/store.ts", line: 31 },
  ],
  boundary: ["src/routes", "src/projects"],
};

export const FINDINGS_FORM: readonly string[] = [
  "The `json` block of your report holds the list `findings` at its top level, beside the other lists it asks for, if any:",
  "",
  "```json",
  ...JSON.stringify({ findings: [EXAMPLE_FINDING, EXAMPLE_DECOUPLING_FINDING] }, null, 2).split("\n"),
  "```",
  "",
  "- `findings` is always there, `[]` when there is nothing to record",
  "- Every entry has all fields of the first example, none blank; one fault refuses the whole block",
  "- `boundary` is the only optional field: a list of at least two different folders relative to the repository's root, only on a decoupling finding. No other field is allowed",
  `- \`category\`: one of ${EXPLORATION_CATEGORIES.join(", ")}; \`impact\`: one of ${IMPACTS.join(", ")}`,
  "- `problem`: what happens, when and for whom, with the lines quoted that prove it; it may be Markdown, with quotes and line breaks escaped as JSON asks",
  "- `evidence`: at least one entry, each of one of these two forms:",
  "  - `file` and `line`: one path relative to the repository's root, and a whole number from 1, the line of that file itself (look it up with `grep -n`)",
  "  - `command` with `input`, `output` or both: a command you ran and what it was given or printed, cut to what matters",
  "- `title` and `area` are one line each",
  "",
];

/** The `findings` list of a report's block; throws an Error naming the entry that breaks a rule. */
export function findingsAt(value: unknown, place: string): FindingProposal[] {
  return listAt(value, place, findingAt);
}

function findingAt(entry: unknown, place: string): FindingProposal {
  const finding = proposalAt(entry, place);
  const categories: readonly string[] = EXPLORATION_CATEGORIES;
  if (!categories.includes(finding.category)) {
    throw new Error(`${place}: field category must be one of ${categories.join(", ")}, got ${JSON.stringify(finding.category)}`);
  }
  if (finding.area.trim() === "") throw new Error(`${place}: field area must not be blank`);
  return finding;
}

function proposalAt(entry: unknown, place: string): FindingProposal {
  try {
    return findingProposal(entry);
  } catch (error) {
    throw new Error(`${place}: ${(error as Error).message}`);
  }
}

/**
 * What a finder is told about the findings recorded already, which are written into `workDirectory`;
 * no lines when no exploration of the repository has a finding.
 */
export async function knownFindingsRules(store: ResolvedStore, workDirectory: string): Promise<string[]> {
  const knownLines = await knownFindingLines(store);
  if (knownLines.length === 0) return [];
  const listPath = join(workDirectory, KNOWN_FINDINGS_FILE);
  await Bun.write(listPath, `${knownLines.join("\n")}\n`);
  return [
    "## Findings already known",
    "",
    `The findings recorded in this and in earlier explorations of the repository are in \`${listPath}\`, one per line:`,
    "`places | category | title | exploration finding-id | verdict`, for a resolved one followed by `| outcome at commit`. A place is `file:line` or a command.",
    "",
    "- Before you record a finding, search that file for the files and folders you are about to report on; do not read it whole",
    "- A known finding is not recorded again, whether it is open, rejected or dropped on purpose",
    "- One marked fixed or obsolete is recorded again only when the present source still shows the problem",
    "",
  ];
}

/** One line per finding of every exploration of the repository, duplicates left out. */
async function knownFindingLines(store: ResolvedStore): Promise<string[]> {
  const lines: string[] = [];
  for (const name of await explorationNames(store)) {
    const findings = await readKnownFindings(store, name);
    const originals = findings.filter(({ status }) => status !== "duplicate");
    lines.push(...originals.map((finding) => knownFindingLine(name, finding)));
  }
  return lines;
}

async function explorationNames(store: ResolvedStore): Promise<string[]> {
  try {
    const entries = await readdir(join(store.directory, EXPLORATIONS_DIRECTORY), { withFileTypes: true });
    return entries.filter((entry) => entry.isDirectory()).map(({ name }) => name).sort();
  } catch (error) {
    const hasNoExplorations = (error as NodeJS.ErrnoException).code === "ENOENT";
    if (!hasNoExplorations) throw error;
    return [];
  }
}

async function readKnownFindings(store: ResolvedStore, name: string): Promise<Finding[]> {
  const exploration = `${store.store}/${EXPLORATIONS_DIRECTORY}/${name}`;
  try {
    return await readFindings(exploration, { root: store.root });
  } catch (error) {
    throw new Error(`the known findings of ${exploration} cannot be read: ${(error as Error).message}`, { cause: error });
  }
}

function knownFindingLine(exploration: string, finding: Finding): string {
  const { evidence, category, title, id, status, resolution, resolved_commit } = finding;
  const places = evidence.map(evidencePlace).join(", ").replace(/\s+/g, " ");
  const fields = [places, category, title, `${exploration} ${id}`, status];
  if (resolution) fields.push(`${resolution} at ${resolved_commit}`);
  return fields.join(" | ");
}

/** The memory_store path of the run's exploration, which is started when missing and else continued. */
export async function openRunExploration(store: ResolvedStore, name: string): Promise<string> {
  const exploration = explorationPath(store, name);
  if (await isStarted(store, exploration)) return exploration;
  const start = { goal: EXPLORATION_GOAL, yardstick: EXPLORATION_YARDSTICK, repository: store.store };
  await startExploration(exploration, start, { root: store.root });
  return exploration;
}

async function isStarted(store: ResolvedStore, exploration: string): Promise<boolean> {
  try {
    await readFindings(exploration, { root: store.root });
    return true;
  } catch (error) {
    const isMissing = error instanceof MemoryStoreError && error.code === "not_found";
    if (!isMissing) throw error;
    return false;
  }
}

/** The memory_store path of the exploration `name`; throws for a name that is no valid path part. */
export function explorationPath(store: ResolvedStore, name: string): string {
  const isOnePart = splitPath(name).length === 1;
  if (!isOnePart) throw new Error(`the name of an exploration must be one path part, got ${JSON.stringify(name)}`);
  return `${store.store}/${EXPLORATIONS_DIRECTORY}/${name}`;
}
