/**
 * The explainers namespace: `explainers.wake`, `explainers.cleanUp` and `explainers.get` over the explainer of a
 * repository's reported findings (`agents/explainers.ts`, contract finding-explainer).
 * - Called by whoever stores a finding, by gigachad's backend at its start and every five minutes, and by the user's
 *   clean-up button. Without a view they are offered to no agent
 * - `repo` is any folder of a git repository; the answers name its primary checkout
 */
import { opt, str } from "harness-bridge/schema";
import { cleanUpFindings, explainerState, wakeExplainers } from "../agents/explainers.ts";
import { action, namespace, primaryOf } from "./action.ts";

const FOLDER = str({ description: "A path inside the git repository; neither factory.yaml nor registration is needed" });
const STATE = "{repo, running: explain | clean-up | null, findings: [{exploration, id}] of that run, waiting: findings still to be explained, coolingDownUntil, cleanUp: {since, left} | null}";

export const EXPLAINERS = namespace({
  name: "explainers",
  actions: {
    "explainers.wake": action({
      summary: "Let the explainer look for reported findings that wait for an explanation",
      help: [
        "- Starts the repository's explainer where critical or high reported findings wait, a clean-up is unfinished or a run was cut off, and none runs; safe to repeat",
        "- Without `repo`: every repository woken before; one that fails is left out and keeps no other from its turn",
        `- Answers {explainers: [${STATE}]}, as found before the start`,
        "- From a sandbox it starts nothing and only answers",
      ].join("\n"),
      params: { repo: opt(FOLDER) },
      mutates: true,
      run: async ({ repo }, { cwd, env }) => wakeExplainers(repo === undefined ? undefined : await primaryOf(repo, cwd), env),
    }),
    "explainers.cleanUp": action({
      summary: "Have the explainer check all open findings of every log of a repository, and close or merge those that no longer hold",
      help: [
        `- Answers at once with ${STATE}; the findings are checked in the background, one run after another`,
        "- Refused while an earlier clean-up is unfinished, from a sandbox, and for a repository whose folder name can hold no findings",
      ].join("\n"),
      params: { repo: FOLDER },
      mutates: true,
      run: async ({ repo }, { cwd, env }) => cleanUpFindings(await primaryOf(repo, cwd), env),
    }),
    "explainers.get": action({
      summary: "What the explainer of a repository does now and what waits for it",
      help: `- Answers ${STATE}`,
      params: { repo: FOLDER },
      mutates: false,
      run: async ({ repo }, { cwd }) => explainerState(await primaryOf(repo, cwd)),
    }),
  },
});
