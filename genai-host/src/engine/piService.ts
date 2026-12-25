// Keeper of the Pi engine service: run by run-pi-engine.sh as the main process of gigachad-bot-pi-engine.service (or
// of run.sh in development), so that harness-bridge's `connectPi` starts the service from here, in this unit's
// cgroup. It is the one process of gigachad that starts or replaces the service: genai-host's engine bridge only uses a
// running one, since its restart would end the running turns of a service in its own cgroup.
// - Connects with `connectPi`'s default dirs, like genai-host, so both reach the one service of
//   `<agentDir>/harness-bridge`
// - A service started from here inherits this process's environment: the launcher exports the gateway variables
// - Connects afresh every 2 s, well within the time genai-host's calls wait for a service (`index.ts`): that starts
//   the service again after a crash and replaces an idle one started from other sources than this keeper (a busy one
//   refuses and is replaced on a later round, once idle)
// - A keeper whose own sources changed on disk replaces nothing: during a deploy the checkout may be half updated or lack
//   packages. The keeper restarted at the deploy's end, after run-pi-engine.sh installed them, replaces the service
// - The only client that sets `replaceOutdatedSources`: genai-host and agent-factory connect to the same service from
//   checkouts of their own and would replace each other's in turns
// - Tells systemd it is ready (`systemd-notify --ready`; the unit is `Type=notify`) after its first connect, so genai-host,
//   ordered after the unit, finds the service up
// - A failed connect is logged and tried again, never an exit: an exit would only restart the unit. Ending this
//   process leaves the service running (the unit's `KillMode=process`)
// Runs only as the main module; `piService.test.ts` imports `keepServiceUp` and `connectToCurrentService` and drives the rounds.
// Uses harness-bridge only through `harness-bridge/pi`'s `connectPi` and the `Engine` it returns.
import type { Engine } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

const CONNECT_INTERVAL_MS = 2_000;

type ConnectOptions = NonNullable<Parameters<typeof connectPi>[0]>;

export type KeeperOptions = {
  /** Reaches the service, starting it when none runs. */
  connect: () => Promise<Pick<Engine, "close">>;
  /** Waits between two rounds. */
  pause: (milliseconds: number) => Promise<void>;
  /** Called once, after the first successful connect. */
  reportReady: () => void;
};

if (import.meta.main) {
  // systemd's readiness socket is this process's alone: a service started from here must not inherit it.
  const systemdNotifySocket = process.env.NOTIFY_SOCKET;
  delete process.env.NOTIFY_SOCKET;
  await keepServiceUp({
    connect: () => connectToCurrentService(),
    pause: Bun.sleep,
    reportReady: () => reportReady(systemdNotifySocket),
  });
}

/** Reaches the service, starting it or, while this process's sources are those on disk, replacing an idle one of others. */
export function connectToCurrentService(options: ConnectOptions = {}): Promise<Engine> {
  return connectPi({ ...options, replaceOutdatedSources: true });
}

/** Connects afresh every round, for as long as `pause` resolves: a failed connect only waits for the next round. */
export async function keepServiceUp({ connect, pause, reportReady }: KeeperOptions): Promise<never> {
  let isReadyReported = false;
  while (true) {
    const isServiceUp = await reachService(connect);
    if (isServiceUp && !isReadyReported) {
      isReadyReported = true;
      reportReady();
    }
    await pause(CONNECT_INTERVAL_MS);
  }
}

/** Connects to the service (starting or replacing it as `connect` does); false when that failed. */
async function reachService(connect: KeeperOptions["connect"]): Promise<boolean> {
  try {
    const engine = await connect();
    await engine.close();
    return true;
  } catch (error) {
    console.error(`The Pi engine service cannot be reached or started: ${error instanceof Error ? error.message : error}`);
    return false;
  }
}

function reportReady(systemdNotifySocket: string | undefined): void {
  console.error("The Pi engine service is up");
  if (systemdNotifySocket === undefined) return;
  Bun.spawnSync(["systemd-notify", "--ready"], { env: { ...process.env, NOTIFY_SOCKET: systemdNotifySocket } });
}
