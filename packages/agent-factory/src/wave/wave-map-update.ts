/**
 * The map update of a wave in review: scouts bring the notes and overviews its own change made stale up to date.
 * Started by the wave runner (`wave-runner.ts`) as a background job that only finds the stale pages (`task/map-gaps.ts`)
 * and sends detached scouts (`agents/scouts.ts`).
 * - Its scouts are plain ones of the wave, told apart by the first words of their concern alone (`isMapUpdateScout`): a
 *   new field or choice value in their record would be refused by running processes of older releases
 * - The scouts' declared commit says which tip an update is for: a running one for the same tip is left alone, one for
 *   an older tip is cancelled before the stale pages are read, so that a page it still wrote counts
 * - All overviews go to one scout, with the directories above them: an overview rewritten by one scout makes a parent
 *   that another one had confirmed stale again
 * - It writes the map's store only, through its scouts, and never changes the wave: a failure is the caller's to log
 * - A page no scout reached stays stale for repo-map; nothing here remembers it
 */
import { repoStoreName } from "memory-store/repo-map";
import { cancelScout, liveScouts, SCOUT_LIMIT, sendScout, type ScoutDeclaration } from "../agents/scouts.ts";
import { diffPaths, git } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { errorText } from "../base/util.ts";
import { ownChangeBase } from "../central-worktree/central.ts";
import { overviewsUpFrom, pagesWrittenForOtherCode, staleMapPages } from "../task/map-gaps.ts";
import type { WaveUpstream } from "./wave-links.ts";
import { centralWithSources } from "./wave-queue.ts";
import type { WaveFold } from "./wave-record.ts";
import { readWave } from "./wave-store.ts";

const CONCERN_START = "Map update of the wave's change";

/** One place of the wave's stays free, so that a scout of its orchestrator never waits behind an update. */
const MAX_UPDATE_SCOUTS = SCOUT_LIMIT - 1;

/** How many pages one scout is given before another is sent: at a few thousand tokens per page (the page, its diff, the write) well within a context. */
const PAGES_PER_SCOUT = 25;

/** A stale page of the map: the note of a file or the overview of a directory ("" the root). */
type StalePage = { kind: "note" | "overview"; path: string; isWrittenForOtherCode: boolean };

/** The tip of a wave's central branch and the commit from which the diff to it is the wave's own change. */
type OwnChange = { tip: string; base: string };

/** Whether a scout belongs to a wave's map update, which answers nobody's question. */
export function isMapUpdateScout({ caller, concern }: Pick<ScoutDeclaration, "caller" | "concern">): boolean {
  return caller.kind === "wave" && concern.startsWith(CONCERN_START);
}

/** Sends the scouts that update the stale pages of the wave's own change; none while an update for the same tip runs. */
export async function updateWaveMap(fold: WaveFold, upstreams: readonly WaveUpstream[], log: (text: string) => void, env?: RunnerEnv): Promise<void> {
  const change = await ownChange(fold, upstreams);
  const running = (await liveScouts({ kind: "wave", id: fold.id })).filter(({ scout }) => isMapUpdateScout(scout.declaration));
  if (running.some(({ scout }) => scout.declaration.commit === change.tip)) return;
  for (const { dir } of running) await cancelScout(dir);

  const pages = await stalePages(fold.repo, change);
  for (const share of sharesOf(pages)) {
    // Read before each scout: a cancel ends the wave's scouts only once this job is over.
    if ((await readWave(fold.id)).fold.stage === "cancelled") return;
    try {
      await sendUpdateScout(fold, change, share, env);
    } catch (error) {
      log(`map update: no scout for ${share.length} stale pages: ${errorText(error)}`);
    }
  }
}

/** The wave's own change; read again when the review moved the branch meanwhile, as tip and base must fit each other. */
async function ownChange(fold: WaveFold, upstreams: readonly WaveUpstream[]): Promise<OwnChange> {
  const readTip = () => git(runCommand, fold.repo, ["rev-parse", `refs/heads/${fold.branch}`]);
  let tip = await readTip();
  for (;;) {
    const base = await ownChangeBase(await centralWithSources(fold, upstreams));
    const tipNow = await readTip();
    if (tipNow === tip) return { tip, base };
    tip = tipNow;
  }
}

/** The stale pages of the change: the notes, then the overviews, each by path so that a directory's pages lie together. */
async function stalePages(repo: string, { tip, base }: OwnChange): Promise<StalePage[]> {
  const changedPaths = await diffPaths(runCommand, repo, base, tip);
  if (changedPaths.length === 0) return [];
  const store = await repoStoreName(repo);
  const stale = await staleMapPages(repo, changedPaths, { store, commit: tip });
  const otherCode = await pagesWrittenForOtherCode(repo, stale, { store, base, commit: tip });
  const notes = stale.staleNotes.map((path): StalePage => ({ kind: "note", path, isWrittenForOtherCode: otherCode.notes.has(path) }));
  const overviews = stale.staleOverviews.map(
    ({ directory }): StalePage => ({ kind: "overview", path: directory, isWrittenForOtherCode: otherCode.overviews.has(directory) }),
  );
  const byPath = (first: StalePage, second: StalePage) => first.path.localeCompare(second.path);
  return [...notes.sort(byPath), ...overviews.sort(byPath)];
}

/**
 * `pages`, notes before overviews, split among as few scouts as their number asks for, each page in one share: evenly,
 * but the last share holds every overview.
 */
function sharesOf(pages: readonly StalePage[]): StalePage[][] {
  if (pages.length === 0) return [];
  const scoutCount = Math.min(MAX_UPDATE_SCOUTS, Math.ceil(pages.length / PAGES_PER_SCOUT));
  const shareSize = Math.ceil(pages.length / scoutCount);
  const noteCount = pages.filter((page) => page.kind === "note").length;
  const lastShareStart = Math.min(noteCount, (scoutCount - 1) * shareSize);
  const earlierShares = Array.from({ length: Math.ceil(lastShareStart / shareSize) }, (_, index) =>
    pages.slice(index * shareSize, Math.min((index + 1) * shareSize, lastShareStart)),
  );
  return [...earlierShares, pages.slice(lastShareStart)];
}

async function sendUpdateScout(fold: WaveFold, change: OwnChange, pages: readonly StalePage[], env: RunnerEnv | undefined): Promise<void> {
  const pagesOf = (kind: StalePage["kind"]) => pages.filter((page) => page.kind === kind);
  const notes = pagesOf("note");
  const overviews = pagesOf("overview").map((page) => page.path);
  const writes = await overviewsUpFrom(fold.repo, overviews, { store: await repoStoreName(fold.repo), commit: change.tip });
  const request = {
    type: "scout" as const,
    task: updateConcern(fold, change, notes, pagesOf("overview")),
    params: { writes, length: "brief" as const },
    caller: { kind: "wave" as const, id: fold.id },
    plan: fold.plan,
    repo: fold.repo,
    waveOverrides: fold.overrides,
    dir: fold.repo,
    commit: change.tip,
  };
  await sendScout(request, env);
}

function updateConcern(fold: WaveFold, { tip, base }: OwnChange, notes: readonly StalePage[], overviews: readonly StalePage[]): string {
  const line = ({ path, isWrittenForOtherCode }: StalePage) => `- ${path === "" ? "(the root)" : path}${isWrittenForOtherCode ? " (other code)" : ""}`;
  const list = (pages: readonly StalePage[]) => pages.map(line).join("\n") || "(none)";
  return `${CONCERN_START}: wave ${fold.tag} at commit ${tip}

Bring the pages of the repository's map listed below up to date with the change of this wave. Your folder holds commit ${tip}; the change is the diff from ${base} to it.

Stale notes, given to no other scout of this wave:
${list(notes)}

Stale overviews, given to no other scout of this wave:
${list(overviews)}

- Work page by page, the notes first, then the overviews, the deepest directory first
- See what changed with your git tool, one file or directory at a time: \`git diff ${base} ${tip} -- <path>\`; read the source only where the diff does not settle whether the page still holds
- A page marked (other code) was written for other code than this change started from, so the diff does not settle it: check its whole text against the source at ${tip} before confirming or rewriting it
- A note: read it with map_read at \`detail\` full, the only level that shows the content hash a write needs
- An overview: it stands whole in this message, with its version (the \`base\` of a write) and the stale reasons that name the diffs to look at; do not read it with map_read
- Confirm a page with map_write when it still holds, else rewrite it
- A write of an overview is refused only when one for the same code was written meanwhile: go on from the one the refusal answers
- A rewritten overview makes the one above it stale: confirm or rewrite that one too, up to the root
- An overview above that is not listed here but stands with stale reasons in this message was already written for other code: check its whole text against the source, like a page marked (other code)
- Explore nothing else and write no other page, also not of a file you read: other scouts own the other pages of this change
- Your report is RESULT alone: how many pages you confirmed and rewrote, and each page you did not reach`;
}
