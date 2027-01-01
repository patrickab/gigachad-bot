/**
 * No secret of the engine's environment or of the factory's caller reaches what the factory runs, end to end
 * (`scenario-kit.ts`): the command line, real git, runners and `pi`; the model scripted. Secrets are made up, and every
 * report holds variable names only.
 */
import { expect } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { connectEngine } from "../base/engine.ts";
import { callCli } from "../base/release-call.ts";
import { ownFactoryRoot } from "../base/release-roots.ts";
import { ASSIGNMENT_ENV } from "../base/thread-record.ts";
import { liveWaveRunners } from "../wave/wave-store.ts";
import { bash, scenario, verdict, write, type Case, type Script } from "./scenario-kit.ts";

const PROVIDER_KEY_NAME = "MADE_UP_PROVIDER_API_KEY";
const PROVIDER_KEY = "made-up-provider-key";
const SECRETS = {
  [PROVIDER_KEY_NAME]: PROVIDER_KEY,
  PI_GATEWAY_TOKEN: "made-up-gateway-token",
  GIGACHAD_DATABASE_URL: "postgresql://made-up:made-up-password@127.0.0.1:1/none",
  MADE_UP_BOX_1: "made-up-unlisted-value",
};
const SECRET_NAMES = Object.keys(SECRETS);

/** A bash command that writes the names of the variables it finds to `<case dir>/<reporter>.names`. */
const reportNames = (reporter: string): string => `compgen -e > "$HOME/${reporter}.names"`;
const reportedNames = (c: Case, reporter: string): string[] => readFileSync(join(c.dir, `${reporter}.names`), "utf8").trim().split("\n");

const script: Script = ({ role }) => (role === "reviewer" ? [bash(reportNames("reviewer"))] : [bash(reportNames("coder")), write("b.txt", "b\n")]);
const afterTool: Script = ({ role }) => (role === "reviewer" ? verdict() : undefined);

function environmentNames(pid: number): string[] {
  const variables = readFileSync(`/proc/${pid}/environ`, "utf8").split("\0").filter(Boolean);
  return variables.map((variable) => variable.slice(0, variable.indexOf("=")));
}

function expectNoSecret(names: string[], reporter: string): void {
  // A report without these is broken, and would pass for a clean one.
  expect(names, reporter).toEqual(expect.arrayContaining(["HOME", "PATH"]));
  expect(names.filter((name) => SECRET_NAMES.includes(name)), reporter).toEqual([]);
}

scenario(
  "secrets of the engine and the caller reach no agent's command, runner or gate, while the model gets its key",
  script,
  async (c) => {
    // First of all: an engine that a runner starts would hold no secret, and the scenario would prove nothing.
    expect(await connectEngine(console.error)).not.toBeNull();
    await c.act("repos.add");

    // Through the command line, which inherits the case's environment.
    const params = { tag: "secrets", title: "feat: wave", request: "review", tasks: [{ key: "x", title: "feat: add b", request: "add b.txt" }] };
    const caller = { cwd: c.repo, env: { ...process.env, [AGENT_VALUE.sessionId]: c.origin } };
    const { wave } = await callCli<{ wave: { id: string } }>(ownFactoryRoot, "waves.start", params, caller);
    let runners: number[] = [];
    await c.until(async () => (runners = await liveWaveRunners(wave.id)).length > 0);
    expectNoSecret(environmentNames(runners[0]!), "runner");

    const waited = await c.wait({ wave: wave.id });
    expect([waited.timedOut, waited.attention]).toEqual([false, []]);
    for (const reporter of ["coder", "reviewer", "gate"]) expectNoSecret(reportedNames(c, reporter), reporter);
    expect(reportedNames(c, "reviewer")).toEqual(expect.arrayContaining([AGENT_VALUE.agentRole, ASSIGNMENT_ENV]));

    expect(new Set(c.calls.map(({ role }) => role))).toEqual(new Set(["coder", "reviewer"]));
    expect(new Set(c.calls.map(({ authorization }) => authorization))).toEqual(new Set([`Bearer ${PROVIDER_KEY}`]));
  },
  { factory: `gates:\n  - [bash, -c, '${reportNames("gate")}']\n`, environment: SECRETS, modelKey: `$${PROVIDER_KEY_NAME}`, afterTool },
);
