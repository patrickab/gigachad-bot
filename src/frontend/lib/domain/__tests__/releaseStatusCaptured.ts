// The real `release.status` answer, as captured from agent-factory ddfc778 (its master) on 2026-12-15, unchanged:
//   bun src/cli.ts release.status '{"repo":"/home/noob/git/agent-factory"}' --json
// Two tasks ran, so it could not promote; no promotion had been started yet.

export const CAPTURED_RELEASE_STATUS = {
  current: "a806cc815ae2dacb45655d51d4fffa7788364937",
  promotedAt: "2026-12-15T20:21:10.278Z",
  master: "ddfc778f47d920dd128ab6856438a326c8b693bf",
  behind: true,
  ahead: 1,
  commits: [
    "feat(release): factory actions release.status and release.promote",
  ],
  running: {
    tasks: 2,
    waves: 0,
  },
  promoting: false,
  canPromote: false,
  lastPromotion: null,
}
