/**
 * `useKeptCliSpecs()`, called once at the top of a test file: the plugin reads the `factory` tool's spec from a CLI child
 * each time it offers the tool (`cliJsonSync` in `register-factory-tool.ts`), each loading the whole core. The file's first read per command, and
 * role for the `factory` tool's (`--tool-spec`), runs that child, its later ones answer the same: a spec's only other
 * input is the code on disk
 */
import { afterAll, beforeAll } from "bun:test";
import { CLI_ENTRY } from "../base/release-call.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";

type SpawnOptions = { env?: Record<string, string | undefined> };
type SpawnSync = (command: string[], options: SpawnOptions) => unknown;

export function useKeptCliSpecs(): void {
  const spawnSync = Bun.spawnSync;
  const keptReads = new Map<string, unknown>();
  const readOnce: SpawnSync = (command, options) => {
    const runChild = () => (spawnSync as SpawnSync)(command, options);
    const isCliRead = Array.isArray(command) && command[1]?.endsWith(`/${CLI_ENTRY}`) === true;
    if (!isCliRead) return runChild();
    const role = command.includes("--tool-spec") ? options.env?.[AGENT_VALUE.agentRole] : null;
    const read = JSON.stringify([command, role]);
    if (!keptReads.has(read)) keptReads.set(read, runChild());
    return keptReads.get(read);
  };
  beforeAll(() => {
    Bun.spawnSync = readOnce as typeof Bun.spawnSync;
  });
  afterAll(() => {
    Bun.spawnSync = spawnSync;
  });
}
