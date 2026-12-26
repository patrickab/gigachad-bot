/**
 * The notices namespace: the notifier's look in the core (contract plugin-calls). `notices.pending` claims what is due
 * to a session and answers it with what the plugin draws and watches (`lookNotices`, `notify/notice-look.ts`);
 * `notices.delivered` records the pool messages it delivered; `notices.release` undoes the claims of what it could not deliver; `notices.claim` claims a waited scout's report.
 * - The plugin sends what it is answered and keeps no notice of its own; it retries claimed interrupted work through its
 *   own `factoryCall` and looks again, so the retried work is read afresh
 * - What only the plugin process knows comes in as params and goes back in the answer
 * - No action here has a view: no role's `factory` tool offers them
 * - Built by `noticesNamespace`: the namespaces' notices come in from `namespaces.ts`, which imports this module
 */
import { arr, bool, int, obj, opt, str } from "harness-bridge/schema";
import { action, namespace } from "./action.ts";
import { claimNotices, releaseSendings } from "../notify/notified.ts";
import { scoutNoticeKey, type NamespaceNotices } from "../notify/notify.ts";
import { lookNotices } from "../notify/notice-look.ts";
import { recordDeliveredMessages, releaseMessages } from "../notify/supervisor-inbox.ts";

const IDS = opt(arr(str()));

/** The namespace; `namespaceNotices` (`namespaces.ts`) turns the items a look read into every namespace's notices. */
export function noticesNamespace(namespaceNotices: NamespaceNotices) {
  return namespace({
    name: "notices",
    actions: {
      "notices.pending": action({
        summary: "Claim and answer the notices due to a Pi session: the notifier's look",
        help: [
          "- `origin`: the session; `repo`: its primary checkout, whose origin-less plan waves report to it",
          "- `lastTurnAt`: informing notices of older states come folded",
          "- `tree`: true for a session that draws the waves widget; else the answer's `tree` is null and no brainstorm is watched",
          "- `skip`: ids not read again (final tasks and waves, settled peers' tasks, reported and waited scouts)",
          "- `deliverer`: the notifier that delivers (`notifier`, its own id) and the `pid` of its process, which must outlive the call; without it no pool message is answered",
          "- Answers `{retries, notices, messagesFailure, tree, tasks, settled, scouts, watch, lookAgainAt}`: every notice answered is claimed, so no other call answers it again",
          "- `lookAgainAt`: when a notice held back now is due, though no watched file changes; null: none is held",
          "- A notice's `sendings`: what `notices.release` takes when it could not be delivered",
          "- A pool message's `claim`: what `notices.delivered` takes once it was delivered, else `notices.release`",
          "- `messagesFailure`: why the pool messages could not be fetched; null: they were",
        ].join("\n"),
        params: {
          origin: str({ minLength: 1 }),
          repo: opt(str()),
          lastTurnAt: opt(str()),
          tree: opt(bool()),
          deliverer: opt(obj({ notifier: str({ minLength: 1 }), pid: int() })),
          skip: opt(obj({ tasks: IDS, waves: IDS, peers: IDS, scouts: IDS })),
        },
        mutates: true,
        run: async (params) =>
          lookNotices(
            {
              origin: params.origin,
              repo: params.repo ?? null,
              lastTurnAt: params.lastTurnAt ?? null,
              hasTree: params.tree === true,
              deliverer: params.deliverer,
              skip: { tasks: new Set(params.skip?.tasks), waves: new Set(params.skip?.waves), peers: new Set(params.skip?.peers), scouts: new Set(params.skip?.scouts) },
            },
            namespaceNotices,
          ),
      }),
      "notices.release": action({
        summary: "Undo the claims of notices that were not delivered: the next look answers them again",
        help: "- `sendings`, `claims`: of the undelivered notices, as `notices.pending` answered them; one released already is skipped",
        params: { sendings: arr(str({ minLength: 1 })), claims: IDS },
        mutates: true,
        run: async (params) => {
          await releaseSendings(params.sendings);
          await releaseMessages(params.claims ?? []);
          return {};
        },
      }),
      "notices.delivered": action({
        summary: "Record pool messages as delivered to their supervisor: no look answers them again",
        help: "- `claims`: of the delivered messages, as `notices.pending` answered them",
        params: { claims: arr(str({ minLength: 1 })) },
        mutates: true,
        run: async (params) => {
          await recordDeliveredMessages(params.claims);
          return {};
        },
      }),
      "notices.claim": action({
        summary: "Claim a waited scout's report notice for a session",
        help: "- Answers `{claimed}`: true only for the call that claimed the key; false when it was delivered already (as a factory report)",
        params: { origin: str({ minLength: 1 }), scout: str({ minLength: 1 }) },
        mutates: true,
        run: async (params) => {
          const claimed = await claimNotices([{ key: scoutNoticeKey(params.scout) }]);
          return { claimed: claimed.length > 0 };
        },
      }),
    },
  });
}
