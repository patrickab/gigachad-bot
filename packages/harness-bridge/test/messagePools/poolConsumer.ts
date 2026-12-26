// A consumer of the message pools as `endToEnd.test.ts` needs it: pools with a table as owner, and a tool server that
// serves them. Run as a program (`bun poolConsumer.ts <agentDir> <stateDir> <directory>`, the first two of a running Pi
// service) it prints the server's URL and lives until it is killed.
// - Everything it keeps lies in `directory`, so a second one continues what the first left; only one can be open at a time
// - The owner reads `owner.json` at every call: a test changes who is in the pool by writing it
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { Engine, SessionId } from "harness-bridge";
import { openMessagePools, type Address, type MessagePools, type PoolOwner } from "harness-bridge/message-pools";
import { connectPi } from "harness-bridge/pi";
import { createToolServer, type RunningToolServer } from "harness-bridge/tools";

import { fakePiNativeCommand } from "../support/fakePi";

export const SERVER_NAME = "crew-tools";
export const TOOL_NAME = "crew_messages";
export const OUTSIDE_TOKEN = "f".repeat(64);
const POOL = { name: "crew", purpose: "Builds the thing" };

/** The address each session of the one pool has now. */
export type Seating = Record<SessionId, Address>;

export type PoolConsumer = { pools: MessagePools; server: RunningToolServer };

const seatingFileOf = (directory: string) => join(directory, "owner.json");

export async function writeSeating(directory: string, seating: Seating): Promise<void> {
  await writeFile(seatingFileOf(directory), JSON.stringify(seating));
}

export async function openPoolConsumer(directory: string, engine: Engine): Promise<PoolConsumer> {
  const pools = await openMessagePools({
    owner: tableOwner(directory),
    engine,
    statePath: join(directory, "messages.sqlite"),
  });
  const server = await createToolServer({
    name: SERVER_NAME,
    engine,
    tools: [pools.tool({ name: TOOL_NAME })],
    statePath: join(directory, "tool-tokens.json"),
    fixedTokens: [{ token: OUTSIDE_TOKEN, role: "terminal", tools: [TOOL_NAME] }],
    messagePools: pools,
  });
  return { pools, server };
}

function tableOwner(directory: string): PoolOwner {
  const readSeating = async () => JSON.parse(await readFile(seatingFileOf(directory), "utf8")) as Seating;
  return {
    async seatsOf(session) {
      const address = (await readSeating())[session];
      return address === undefined ? [] : [{ pool: POOL, address }];
    },
    async members() {
      const addresses = Object.values(await readSeating()) as Address[];
      return addresses.map((address) => ({ address, name: null, role: "builds along", isAboveViewer: false }));
    },
    async standing(_pool, address) {
      const isSeated = Object.values(await readSeating()).includes(address);
      return { state: isSeated ? "member" : "unknown" };
    },
  };
}

if (import.meta.main) {
  const [agentDir, stateDir, directory] = process.argv.slice(2);
  const engine = await connectPi({ agentDir: agentDir!, stateDir: stateDir!, piCommand: fakePiNativeCommand() });
  const { server } = await openPoolConsumer(directory!, engine);
  console.log(server.url);
}
