/**
 * Write sample findings into the memory store of a running preview or claimed app, so that the findings overview is judged
 * on real-looking ones.
 *
 * - Run as `factory/preview.sh findings <preview url>`, which names the interpreter in `PREVIEW_PYTHON`;
 *   `factory/preview.sh start` feeds the review preview the same way
 * - The files the samples name are copied into the throwaway repository a thread of the preview works in, so that they
 *   open. `lib.previews.preview_plans` makes it anew with each feeding of plans: feed the findings after it
 * - Invariant: writes below the data folder of the preview the URL names, nowhere else. `lib.previews.preview_plans` finds that
 *   preview and the store its genai-host reads; any other target is refused before anything is written
 * - Running it again replaces the reported log and the sample exploration, changes made to them in the preview included
 * - Only the outdated sample names a commit: a thread of a fed preview works in a throwaway repository, where git has no
 *   commit of this one and every finding that names one reads as outdated
 * - Only the log is written: what the explainer said of the samples is made up here, no agent is started
 */
import { existsSync } from "node:fs";
import { copyFile, mkdir, rm } from "node:fs/promises";
import { dirname, join } from "node:path";

import {
  addFindings, applyExplainerReport, recordExplainFailure, REPORTED_EXPLORATION, reportFinding, resolveFindings, startExploration,
  type Evidence, type Explanation, type FindingOutcome, type FindingReport, type ReportSource,
} from "../packages/memory-store/ts/exploration/index.ts";

const REPOSITORY = "gigachad-bot";
const SAMPLE_EXPLORATION = `${REPOSITORY}/explorations/sample-review`;
/** The file the outdated sample points at; it has changed since the commit that sample names. */
const CHANGED_FILE = "factory/gates.sh";
const CHECKOUT = join(import.meta.dir, "..");

/**
 * Prints the memory store of the preview at the URL and the throwaway repository of its threads, each refused unless
 * what is written there lies in the preview's data.
 */
const PREVIEW_FOLDERS_PROGRAM = `
import json, sys
from pathlib import Path
from lib.previews.preview_plans import FedFolders, _environment_of, _preview_at
from lib.previews.preview_runtime import PreviewError

url, repository = sys.argv[1:]
try:
    state = _preview_at(url)
    reader = next((process for process in state.processes if process.name == "genai_host"), None)
    if reader is None:
        raise PreviewError("The preview runs no genai_host")
    store = _environment_of(reader.pid).get("MEMORY_STORE_ROOT")
    if not store:
        raise PreviewError("The preview's genai_host names no memory store of its own (MEMORY_STORE_ROOT)")
    data_dir = Path(state.data_dir).resolve()
    if not Path(store, repository, "explorations").resolve().is_relative_to(data_dir):
        raise PreviewError(f"The preview's memory store {store} is not its own")
    thread_folder = FedFolders(Path(state.data_dir), Path(store)).copy_of(repository)
    if not thread_folder.resolve().is_relative_to(data_dir):
        raise PreviewError(f"The preview's throwaway repository {thread_folder} is not its own")
except (PreviewError, OSError) as exc:
    sys.exit(str(exc))
print(json.dumps({"store": store, "threadFolder": str(thread_folder)}))
`;

type Impact = FindingReport["impact"];
type Level = "high" | "medium" | "small";

/** What happened to a sample after it was reported: the user resolved it, or the explainer explained, closed or twice failed on it. */
type Outcome =
  | { resolution: "fixed" | "obsolete" | "dropped"; reason: string }
  | { explainerClosedAs: "not-real" | "not-worth" | "fixed" | "outdated"; reason: string }
  | { gain: Level; complexity: Level; explanation: Explanation }
  | { couldNotBeExplained: string };

interface ReportedSample extends FindingReport {
  /** How often it was reported, once when left out. */
  sightings?: number;
  /** Set for the sample a factory agent saw while building a plan. */
  factory?: Pick<ReportSource, "task" | "wave" | "plan">;
  isOutdated?: boolean;
  outcome?: Outcome;
}

interface ExploredSample extends FindingReport {
  area: string;
  boundary?: string[];
  /** Left out: the finding is not checked yet. */
  assessment?: { gain: Level; complexity: Level };
}

const at = (file: string, line: number): Evidence => ({ file, line });
const ran = (command: string, output: string, input?: string): Evidence => ({ command, output, ...(input !== undefined && { input }) });

function sample(category: string, impact: Impact, title: string, problem: string, evidence: Evidence[]): FindingReport {
  return { category, impact, title, problem, evidence };
}

const REPORTED_SAMPLES: ReportedSample[] = [
  {
    ...sample(
      "security", "critical", "A share link keeps answering after its owner revoked it",
      "Revoking removes the link from the panel, but a browser that opened it before can still load the file until the backend restarts. Anyone the link was forwarded to keeps reading.",
      [at("src/backend/routes/share_links.py", 84), ran("curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8001/api/share/<revoked token>", "200")],
    ),
    sightings: 3,
    outcome: {
      gain: "high", complexity: "small",
      explanation: {
        problem: "When you take back a share link, **the page stays reachable** for everyone who had opened it before. The app remembers that the link was valid and does not look again until it is restarted.",
        impact: "Everyone who shares a file and later changes their mind. It happens on every revoked link that was opened at least once, and nothing tells the owner.",
        solutions: [
          { title: "Look the link up on every request", description: "The app asks the database each time whether the link still counts and no longer remembers the answer. Opening a shared file takes a few milliseconds longer.", effort: "small" },
          { title: "Forget the remembered answer on revoking", description: "Taking a link back also removes what the app remembers about it. Every later way to end a link has to do the same.", effort: "small" },
          { title: "Give every link an end date", description: "Links stop working by themselves after a time the owner picks. That needs a new choice in the share panel and a change of the database.", effort: "high" },
        ],
        recommended: 0,
        recommendation: "It closes the gap for every way a link can end, and nobody notices the few milliseconds.",
      },
    },
  },
  sample(
    "data-loss", "critical", "Saving a canvas during a reconnect drops the strokes drawn while offline",
    "After the live connection comes back, the server's copy replaces the local one. Handwriting added in between is gone without a warning.",
    [at("src/frontend/features/editor/canvas/useCollaborativeCanvas.ts", 118)],
  ),
  {
    ...sample(
      "friction", "high", "A failed type check names no file when the baseline is out of date",
      "The coding agent only sees that the step failed, reruns it and reads the script to find the cause. Each such task loses one round.",
      [ran("factory/gates.sh types", "types: FAILED (exit 1)\nrerun: factory/gates.sh types", "a change that fixes a known type error")],
    ),
    sightings: 4,
    outcome: {
      gain: "medium", complexity: "small",
      explanation: {
        problem: "The type check compares its errors with a list of known ones. When a known error was fixed but still stands in that list, the check fails and says only that it failed, not why.",
        impact: "Coding agents that fix an old type error, a few times a week. Each loses one round looking for a mistake it did not make.",
        solutions: [
          { title: "Name the outdated entries", description: "The check prints which entries of the list no longer apply and the command that removes them.", effort: "small" },
          { title: "Remove outdated entries by itself", description: "The check updates the list while it runs. A check would then change files, which none does today.", effort: "medium" },
        ],
        recommended: 0,
        recommendation: "The agent learns at once what to do, and the check stays one that changes nothing.",
      },
    },
    factory: { task: "3f9a1c72-sample-task", wave: "8b2e4d10-sample-wave", plan: `${REPOSITORY}/faster-gates` },
  },
  {
    ...sample(
      "performance", "high", "Opening the sidebar reads every chat in full to show their titles",
      "With a few hundred chats the first paint waits more than two seconds, and the wait grows with every saved message.",
      [at("src/backend/routes/histories.py", 61)],
    ),
    sightings: 2,
    outcome: {
      gain: "high", complexity: "medium",
      explanation: {
        problem: "To show the names of your chats, the app loads every chat with all its messages and then uses only the name.",
        impact: "You, at every start of the app. The wait grows with each message you save.",
        solutions: [
          { title: "Load only the names", description: "The list asks for names and dates alone, a chat's messages are loaded when you open it.", effort: "medium" },
        ],
        recommended: 0,
        recommendation: "It is the only change that keeps the wait from growing.",
      },
    },
  },
  {
    ...sample(
      "data-loss", "high", "Interrupting a check run can leave its database container behind",
      "A second interrupt during the clean-up ends the script before the container is removed. Containers pile up in memory.",
      [at(CHANGED_FILE, 120)],
    ),
    isOutdated: true,
    outcome: {
      gain: "medium", complexity: "small",
      explanation: {
        problem: "Stopping a check run twice in a row ends its tidying up halfway. The test database it started then keeps running unnoticed.",
        impact: "Whoever stops checks by hand, a few times a month. Each leftover takes memory until someone removes it.",
        solutions: [
          { title: "Tidy up without interruption", description: "The script ignores further stops while it removes what it started.", effort: "small" },
          { title: "Remove leftovers at the next run", description: "Every run first looks for databases of runs that are gone. Until then they keep their memory.", effort: "medium" },
        ],
        recommended: 0,
        recommendation: "It keeps leftovers from arising instead of collecting them later.",
      },
    },
  },
  {
    ...sample(
      "security", "high", "The terminal log records the environment of every command",
      "A command started with a token in its environment leaves it readable in the log file of the thread.",
      [at("genai-host/src/explorations.ts", 12)],
    ),
    outcome: { couldNotBeExplained: "The explainer's answer named no solution" },
  },
  sample("performance", "medium", "The notebook editor loads all Jupyter styles even for a markdown file", "The first document of a session opens noticeably later than the following ones.", [at("src/frontend/next.config.mjs", 20)]),
  {
    ...sample("friction", "medium", "Running one vitest case needs the case title typed exactly", "A title with brackets matches nothing and the run reports success with zero tests.", [ran("factory/gates.sh 'lib/format.test.ts::formats (compact)'", "Test Files  1 skipped (1)")]),
    sightings: 2,
  },
  sample("data-loss", "medium", "Undoing a deleted project after a reload is no longer possible", "The undo toast survives the reload, but clicking it does nothing and the project is deleted when its time runs out.", [at("src/frontend/contexts/UndoDeleteContext.tsx", 14)]),
  sample("performance", "medium", "The usage display asks every provider again on each tab switch", "Switching tabs quickly causes visible flicker and can run into a provider's rate limit.", [at("src/backend/routes/pi.py", 210)]),
  sample("security", "medium", "Error messages of the file routes include absolute paths", "Someone with a share link learns the user name and folder layout of the machine from a missing file.", [at("src/backend/routes/pi.py", 95)]),
  sample("friction", "medium", "The redeploy log does not say which services it restarted", "After a deploy one has to compare start times of the units to know whether the backend runs the new code.", [ran("./redeploy.sh", "Deployed 4a1c9e2. Done.")]),
  sample("performance", "medium", "PDF pages outside the view are drawn again on every zoom step", "Zooming a long document stutters for about a second per step.", [at("src/frontend/components/content/pdf/PdfPages.tsx", 30)]),
  sample("data-loss", "medium", "A renamed workbench document loses the list of its chats", "The chats still exist but are no longer offered beside the file.", [at("src/lib/content/workbench.py", 8)]),
  {
    ...sample("performance", "high", "Every backend start scans all preview folders one after the other", "A machine with many old previews answers its first request late.", [at("src/lib/previews/preview_runtime.py", 505)]),
    outcome: { resolution: "fixed", reason: "The scan now runs after the server is up" },
  },
  {
    ...sample("friction", "medium", "The gate script printed no rerun line after a timeout", "Agents guessed which step to repeat.", [at("factory/gates.sh", 57)]),
    outcome: { explainerClosedAs: "outdated", reason: "The step that timed out no longer exists" },
  },
  {
    ...sample("security", "medium", "The development login accepts any user name", "On the development stack every request runs as whoever the variable names.", [at("run.sh", 25)]),
    outcome: { resolution: "dropped", reason: "Intended: the development stack listens on loopback only" },
  },
  {
    ...sample("performance", "medium", "The background animation keeps drawing in hidden tabs", "A laptop fan spins up although the app is not visible.", [at("src/frontend/features/ambient/AmbientBackdrop.tsx", 40)]),
    outcome: { explainerClosedAs: "not-worth", reason: "Not worth the added code, browsers throttle hidden tabs" },
  },
  {
    ...sample("data-loss", "high", "Two devices editing one note overwrite each other", "The later save wins and the earlier text is gone.", [at("src/backend/routes/documents.py", 130)]),
    outcome: { explainerClosedAs: "not-real", reason: "Saves carry the version they were based on, the second one is refused and merged" },
  },
  {
    ...sample("security", "critical", "The preview gate forwards requests without checking the login", "Anyone on the network could reach a preview.", [at("src/backend/preview_gate.py", 70)]),
    outcome: { explainerClosedAs: "not-real", reason: "The gate refuses every request without the host capability, a test covers it" },
  },
];

const EXPLORED_SAMPLES: ExploredSample[] = [
  {
    ...sample("bug", "high", "Searching sessions on the phone ignores chats without a title", "A new chat cannot be found by its first message.", [at("src/frontend/features/mobile/sessions/sessionEntries.ts", 52)]),
    area: "phone UI", assessment: { gain: "high", complexity: "small" },
  },
  {
    ...sample("bug", "medium", "The presenter timer restarts when the notes are toggled", "A speaker loses track of the elapsed time during a talk.", [at("src/frontend/features/latex/present/PresenterView.tsx", 70)]),
    area: "presentation", assessment: { gain: "medium", complexity: "medium" },
  },
  {
    ...sample("bug", "medium", "A kanban card dropped on its own column moves to the end", "Reordering by hand is undone by a small slip of the mouse.", [at("src/frontend/features/projects/ProjectDashboard.tsx", 34)]),
    area: "project board",
  },
  {
    ...sample("security", "high", "Plugin actions run without checking which project calls them", "A page of one project can trigger the actions of another.", [at("src/backend/routes/pi.py", 140)]),
    area: "plugins", assessment: { gain: "high", complexity: "high" },
  },
  {
    ...sample("performance", "medium", "The module map is rendered again for every file of a change", "Landing a large change takes minutes longer than its tests.", [ran("repo-map render .", "rendered 812 pages in 41.3 s")]),
    area: "repository map", assessment: { gain: "medium", complexity: "small" },
  },
  {
    ...sample("performance", "medium", "Code blocks are highlighted again while an answer streams", "Long answers with code scroll unevenly.", [at("src/frontend/packages/chat-ui/src/index.ts", 9)]),
    area: "chat display", assessment: { gain: "small", complexity: "small" },
  },
  {
    ...sample("structure", "medium", "Preview URLs are parsed in two places with different rules", "A change of the URL's shape has to be found twice.", [at("src/lib/previews/preview_plans.py", 63), at("src/lib/previews/preview_runtime.py", 40)]),
    area: "previews", boundary: ["src/lib", "src/backend"], assessment: { gain: "small", complexity: "medium" },
  },
  {
    ...sample("map error", "medium", "The map says the diagram service stores layouts itself", "An agent looks for the storage in the wrong folder; the backend keeps the layouts.", [at("src/c4/ops/plan.ts", 1)]),
    area: "diagrams",
  },
];

interface PreviewFolders {
  store: string;
  /** Exists once the preview was fed with plans. */
  threadFolder: string;
}

/** Where the running preview at `url` is fed; throws when it has no memory store that only the preview writes. */
function previewFolders(url: string): PreviewFolders {
  const python = process.env.PREVIEW_PYTHON;
  if (!python) throw new Error("PREVIEW_PYTHON is not set: run factory/preview.sh findings <preview url>");
  const lookup = Bun.spawnSync([python, "-c", PREVIEW_FOLDERS_PROGRAM, url, REPOSITORY], {
    env: { ...process.env, PYTHONPATH: join(CHECKOUT, "src") },
  });
  if (!lookup.success) throw new Error(lookup.stderr.toString().trim());
  return JSON.parse(lookup.stdout.toString()) as PreviewFolders;
}

async function copySampleFiles(threadFolder: string): Promise<void> {
  const evidence = [...REPORTED_SAMPLES, ...EXPLORED_SAMPLES].flatMap((finding) => finding.evidence);
  const files = new Set(evidence.flatMap((entry) => ("file" in entry ? [entry.file] : [])));
  for (const file of files) {
    const copy = join(threadFolder, file);
    await mkdir(dirname(copy), { recursive: true });
    await copyFile(join(CHECKOUT, file), copy);
  }
}

function commitsChanging(file: string): string[] {
  const log = Bun.spawnSync(["git", "log", "-2", "--format=%H", "--", file], { cwd: CHECKOUT });
  if (!log.success) throw new Error(`git log failed: ${log.stderr.toString().trim()}`);
  return log.stdout.toString().trim().split("\n");
}

async function writeReported(root: string): Promise<void> {
  const [latestCommit = "", earlierCommit] = commitsChanging(CHANGED_FILE);
  if (!earlierCommit) throw new Error(`${CHANGED_FILE} has no earlier version the outdated sample could name`);
  const log = `${REPOSITORY}/explorations/${REPORTED_EXPLORATION}`;

  for (const [index, { sightings = 1, factory, isOutdated, outcome, ...report }] of REPORTED_SAMPLES.entries()) {
    const source: ReportSource = {
      session: `sample-session-${index + 1}`,
      by: factory ? "coder" : "chat",
      ...factory,
      ...(isOutdated && { commit: earlierCommit }),
    };
    const { finding } = await reportFinding(REPOSITORY, report, source, { root });
    for (let again = 2; again <= sightings; again++) {
      await reportFinding(REPOSITORY, report, { ...source, session: `${source.session}-${again}` }, { root });
    }
    if (outcome) await writeOutcome(log, finding.id, outcome, latestCommit, root);
  }
}

async function writeOutcome(log: string, id: string, outcome: Outcome, commit: string, root: string): Promise<void> {
  if ("resolution" in outcome) {
    const checkedAt = outcome.resolution === "dropped" ? undefined : commit;
    await resolveFindings(log, [id], { ...outcome, commit: checkedAt }, "user", { root });
  } else if ("explainerClosedAs" in outcome) {
    await settle(log, [{ id, outcome: outcome.explainerClosedAs, reason: outcome.reason }], commit, root);
  } else if ("explanation" in outcome) {
    await settle(log, [{ id, outcome: "real", reason: "The evidence holds", ...outcome }], commit, root);
  } else {
    // After two failures a finding no longer waits for an explanation.
    const run = { exploration: log, kind: "explain" as const, ids: [id], commit };
    for (let failure = 1; failure <= 2; failure++) await recordExplainFailure(run, outcome.couldNotBeExplained, "explainer", { root });
  }
}

async function writeExploration(root: string): Promise<void> {
  const start = { goal: "Find what is worth improving in the app", yardstick: "A user or an agent notices the difference", repository: REPOSITORY };
  await startExploration(SAMPLE_EXPLORATION, start, { root });
  const proposals = EXPLORED_SAMPLES.map(({ assessment, boundary = [], ...proposal }) => ({ ...proposal, boundary }));
  const added = await addFindings(SAMPLE_EXPLORATION, proposals, "finder", { root });

  const outcomes = added.flatMap((finding, index): FindingOutcome[] => {
    const { assessment, ...report } = EXPLORED_SAMPLES[index]!;
    if (!assessment) return [];
    const explanation = sampleExplanation(report);
    return [{ id: finding.id, outcome: "real", reason: "The evidence holds", ...assessment, explanation }];
  });
  // None of these outcomes resolves a finding, so the run's commit is stored nowhere.
  await settle(SAMPLE_EXPLORATION, outcomes, "", root);
}

/** The explanation a real finding of critical or high impact needs; a medium one's is not stored. */
function sampleExplanation({ title, problem }: FindingReport): Explanation {
  const solution = { title: "Fix it where it happens", description: `Change the named code so that this no longer holds: ${title}`, effort: "small" as const };
  return { problem, impact: title, solutions: [solution], recommended: 0, recommendation: "It is the smallest change that removes the problem" };
}

async function settle(exploration: string, outcomes: FindingOutcome[], commit: string, root: string): Promise<void> {
  const run = { exploration, kind: "explain" as const, ids: outcomes.map(({ id }) => id), commit };
  const { missed, refused } = await applyExplainerReport(run, { findings: outcomes }, "explainer", { root });
  const [unused] = [...missed, ...refused];
  if (unused) throw new Error(`The outcome on ${unused.id} was not applied: ${unused.reason}`);
}

async function feedFindings(url: string): Promise<string> {
  const { store: root, threadFolder } = previewFolders(url);
  for (const exploration of [`${REPOSITORY}/explorations/${REPORTED_EXPLORATION}`, SAMPLE_EXPLORATION]) {
    await rm(join(root, exploration), { recursive: true, force: true });
  }
  await writeReported(root);
  await writeExploration(root);
  if (existsSync(threadFolder)) await copySampleFiles(threadFolder);
  const count = REPORTED_SAMPLES.length + EXPLORED_SAMPLES.length;
  return `${count} sample findings of ${REPOSITORY} are in the preview. Open a thread in a ${REPOSITORY} folder, then the findings from the project's row in the sidebar or with i.`;
}

const [url, ...extraArguments] = process.argv.slice(2);
if (!url || extraArguments.length > 0) {
  console.error("usage: factory/preview.sh findings <preview url>");
  process.exit(2);
}
try {
  console.log(await feedFindings(url));
} catch (error) {
  console.error(`The preview was not fed with sample findings: ${(error as Error).message}`);
  process.exit(1);
}
