/**
 * The running preview around a wave's final review, its one UI check (contracts review-preview, review-ui-checks,
 * review-scheduling): when the wave's change against its target touches a `review_preview.user_visible` path, `start`
 * runs before the review and `stop` after it, both in a prepared folder borrowed at the central branch's reviewed commit
 * for as long as the preview runs (`pool/borrowed-folder.ts`), never in the reviewer's own folder, which is bare; the
 * reviewer gets the browser values only while the preview is ready. Task reviews run none, and a review without a due UI check
 * borrows nothing.
 * - `start` and `stop` get `FACTORY_TASK_ID` = the wave's id: a repository's script may rely only on it being unique
 *   to the reviewed checkout
 * - `stop` runs after every `start`, also a failed, timed-out or cancelled one, beside the close of the review's
 *   browser; both end before the folder is given back
 * - A cancel cuts `start` and the wait for its URL short and skips the review; the clean-up goes through an executor it
 *   does not reach. A stopped wave runner is killed after 10 s, so the clean-up must start at once: `stop` never waits
 *   for the browser
 * - `start` runs on the folder's packages refreshed first (`refreshSlotPackages`); a failed refresh fails the review
 * - Ready = `start` exited 0, its last non-empty stdout line is an http(s) URL, and one request to it answers < 500
 * - A UI review is never silently skipped: a preview that did not come up, or a verdict without a UI check, is
 *   recorded as `not_checked` checks (`recordedUiChecks`)
 * Used by the final review of `review-each.ts` and by `wave-review.ts`, which runs a final review when the check is
 * due (`isUiCheckDue`); the browser values and their close are `task/review-browser.ts`'s.
 */
import { mkdir } from "node:fs/promises";
import type { UiCheck } from "../answers.ts";
import type { ReviewPreview } from "../base/config.ts";
import type { Exec } from "../base/run.ts";
import { errorText, oneLine } from "../base/util.ts";
import { withBorrowedFolder } from "../pool/borrowed-folder.ts";
import { refreshSlotPackages, type SlotDependencies } from "../pool/pi-slots-folder.ts";
import type { SlotOwner } from "../pool/pi-slots.ts";
import { closeBrowser } from "../pool/app-claims.ts";
import { saveDeadTaskWork } from "../task/prepare-branch.ts";
import { REVIEW_BROWSER_SESSION_VALUE, REVIEW_PREVIEW_URL_VALUE, REVIEW_SCREENSHOTS_VALUE } from "../task/review-browser.ts";

const READY_REQUEST_TIMEOUT_MS = 30_000;
const CANCEL_POLL_MS = 200;
const STOP_TIMEOUT_MS = 120_000;
const START_STDOUT_KEEP_CHARS = 64_000;
const REASON_TAIL_CHARS = 1_000;
const SERVER_ERROR_STATUS = 500;

/** The wave's final review a preview runs for. */
export interface WavePreviewRequest {
  declaration: ReviewPreview | undefined;
  /** The paths of the wave's whole change against its target. */
  changed: readonly string[];
  waveId: string;
  /** The repository, reviewed commit and `.deps` links of the folder borrowed as cwd of `start` and `stop`. */
  repo: string;
  commit: string;
  dependencies?: SlotDependencies;
  /** This review's agent-browser session. */
  session: string;
  /** This review's screenshot directory, created once the preview is ready. */
  screenshots: string;
}

/** A user-visible review's preview: ready with its URL and the reviewer's browser values, or why not. */
export type PreviewState = { isReady: true; url: string; values: Record<string, string> } | { isReady: false; reason: string };

export interface WavePreviewDeps {
  /** Runs `start`; a cancel may prevent or kill it. */
  exec: Exec;
  /** Runs `stop` and the browser's close; a cancel must neither prevent nor kill it. */
  cleanup: Exec;
  cancelled: () => boolean;
  log: (text: string) => void;
}

/** Whether a changed path matches one of the declared user-visible globs. */
export function isUserVisibleChange(userVisible: readonly string[], changed: readonly string[]): boolean {
  const globs = userVisible.map((pattern) => new Bun.Glob(pattern));
  return changed.some((path) => globs.some((glob) => glob.match(path)));
}

/** Whether the wave's UI check is due: `review_preview` declared and the wave's `changed` paths user-visible. */
export function isUiCheckDue(declaration: ReviewPreview | undefined, changed: readonly string[]): declaration is ReviewPreview {
  return declaration !== undefined && isUserVisibleChange(declaration.user_visible, changed);
}

const tailOf = (output: string): string => output.trim().slice(-REASON_TAIL_CHARS);

/** The URL `start` printed as its last non-empty stdout line, null when that is no absolute http(s) URL. */
function printedUrl(stdout: string): URL | null {
  const lastLine = stdout.trim().split("\n").at(-1)?.trim() ?? "";
  if (!URL.canParse(lastLine)) return null;
  const url = new URL(lastLine);
  return url.protocol === "http:" || url.protocol === "https:" ? url : null;
}

/** Why the preview at `url` does not serve, null when one request answers below 500; a cancel ends the request. */
async function unservedReason(url: URL, cancelled: () => boolean): Promise<string | null> {
  const cancel = new AbortController();
  const cancelPoll = setInterval(() => cancelled() && cancel.abort(new Error("the review was cancelled")), CANCEL_POLL_MS);
  try {
    const signal = AbortSignal.any([AbortSignal.timeout(READY_REQUEST_TIMEOUT_MS), cancel.signal]);
    const response = await fetch(url, { signal, redirect: "manual" });
    return response.status < SERVER_ERROR_STATUS ? null : `the preview at ${url.href} answered ${response.status}`;
  } catch (error) {
    return `the preview at ${url.href} did not answer: ${errorText(error)}`;
  } finally {
    clearInterval(cancelPoll);
  }
}

async function startPreview({ exec, cancelled }: WavePreviewDeps, request: WavePreviewRequest, declaration: ReviewPreview, folder: string, env: Record<string, string>): Promise<PreviewState> {
  await refreshSlotPackages(folder);
  const timeoutMs = declaration.ready_timeout_s * 1000;
  const result = await exec(declaration.start, { cwd: folder, env, timeoutMs, maxStdoutChars: START_STDOUT_KEEP_CHARS });
  const tail = tailOf(result.output);
  if (result.timedOut) return { isReady: false, reason: `review_preview start timed out after ${declaration.ready_timeout_s} s: ${tail}` };
  if (result.exitCode !== 0) return { isReady: false, reason: `review_preview start exited ${result.exitCode}: ${tail}` };
  const url = result.stdoutTruncated ? null : printedUrl(result.stdout);
  if (url === null) return { isReady: false, reason: `review_preview start printed no preview URL as its last line: ${tail}` };
  const unserved = await unservedReason(url, cancelled);
  if (unserved !== null) return { isReady: false, reason: unserved };
  await mkdir(request.screenshots, { recursive: true });
  const values = { [REVIEW_PREVIEW_URL_VALUE]: url.href, [REVIEW_BROWSER_SESSION_VALUE]: request.session, [REVIEW_SCREENSHOTS_VALUE]: request.screenshots };
  return { isReady: true, url: url.href, values };
}

/**
 * Runs `review` with the wave's preview when its UI check is due (null: no preview applies), then closes the review's
 * browser and stops the preview; a failing close or stop is logged, the verdict stays. Null when cancelled before the
 * review began.
 */
export async function withWavePreview<T>(request: WavePreviewRequest, deps: WavePreviewDeps, review: (preview: PreviewState | null) => Promise<T>): Promise<T | null> {
  const { declaration } = request;
  if (!isUiCheckDue(declaration, request.changed)) return review(null);
  const env = { FACTORY_TASK_ID: request.waveId };
  const { repo, commit, dependencies } = request;
  const owner: SlotOwner = { kind: "wave", id: request.waveId };
  return withBorrowedFolder({ repo, commit, dependencies, owner, saveDeadHolderWork: saveDeadTaskWork }, async (folder) => {
    try {
      const preview = await startPreview(deps, request, declaration, folder, env);
      deps.log(preview.isReady ? `review preview ready at ${preview.url}` : `review preview not ready: ${oneLine(preview.reason)}`);
      if (deps.cancelled()) return null;
      return await review(preview);
    } finally {
      const browserClosed = closeBrowser(deps.cleanup, request.session).catch((error: unknown) => deps.log(`closing the review browser: ${errorText(error)}`));
      const previewStopped = deps.cleanup(declaration.stop, { cwd: folder, env, timeoutMs: STOP_TIMEOUT_MS });
      const [stopped] = await Promise.all([previewStopped, browserClosed]);
      if (stopped.exitCode !== 0) deps.log(`review_preview stop exited ${stopped.exitCode}: ${oneLine(tailOf(stopped.output))}`);
    }
  });
}

/** The reviewer's instruction lines on the preview and the wave's UI checks (`uiChecks`); none when no preview applies. */
export function previewInstruction(preview: PreviewState | null, uiChecks: readonly string[]): string[] {
  if (preview === null) return [];
  if (!preview.isReady) {
    return [`The wave's change is user-visible but its preview did not come up, so the browser tool is refused and its UI checks are recorded as not checked: ${oneLine(preview.reason)}`];
  }
  const checks = uiChecks.length === 0 ? ["No task of the wave names a ui test: check the change's user-visible behaviour."] : ["The wave's UI checks (in ui_checks under these names):", ...uiChecks.map((check) => `- ${check}`)];
  return [`The wave's change is user-visible and the preview of the wave's central branch runs at ${preview.url}: run each UI check of the wave and exercise its user-visible behaviour there with the browser tool, and list each check in ui_checks.`, ...checks];
}

/**
 * The UI checks a final review records: the verdict's own without a preview; with one that did not come up, one
 * `not_checked` check per `ui` test (`uiProves`, else one on the change's user-visible behaviour) carrying the
 * reason; with a ready one whose verdict holds none, one `not_checked` check saying so. Absent: no UI review ran.
 */
export function recordedUiChecks(preview: PreviewState | null, uiProves: readonly string[], verdictChecks: readonly UiCheck[]): UiCheck[] | undefined {
  if (preview === null) return verdictChecks.length > 0 ? [...verdictChecks] : undefined;
  if (!preview.isReady) {
    const checks = uiProves.length > 0 ? uiProves : ["the change's user-visible behaviour"];
    return checks.map((check) => ({ check, result: "not_checked", detail: preview.reason }));
  }
  if (verdictChecks.length > 0) return [...verdictChecks];
  return [{ check: "the change's user-visible behaviour", result: "not_checked", detail: "the preview was ready but the reviewer ran no UI check" }];
}
