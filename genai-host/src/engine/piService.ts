// Keeps the Pi engine service up as the main process of gigachad-bot-pi-engine.service (or of run.sh in development).
// genai-host itself must not start it: a restart of genai-host would end the running turns of a service in its cgroup.
import type { Engine } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";
import { errorMessage } from "../json.ts";

// Well within the time genai-host's calls wait for a service
const CONNECT_INTERVAL_MS = 2_000;

type ConnectOptions = NonNullable<Parameters<typeof connectPi>[0]>;

export type KeeperOptions = {
  connect: () => Promise<Pick<Engine, "close">>;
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

/**
 * Reaches the service, starting it when none runs. An idle one of other sources is replaced, unless this process's own
 * sources changed on disk.
 */
export function connectToCurrentService(options: ConnectOptions = {}): Promise<Engine> {
  // Only the keeper may set this: clients from other checkouts would replace each other's service in turns
  return connectPi({ ...options, replaceOutdatedSources: true });
}

/** Connects afresh every round, for as long as `pause` resolves. */
export async function keepServiceUp({ connect, pause, reportReady }: KeeperOptions): Promise<never> {
  let isReadyReported = false;
  while (true) {
    const isServiceUp = await reachService(connect);
    if (isServiceUp && !isReadyReported) {
      isReadyReported = true;
      // The unit is Type=notify: what systemd orders after it then finds the service up
      reportReady();
    }
    await pause(CONNECT_INTERVAL_MS);
  }
}

async function reachService(connect: KeeperOptions["connect"]): Promise<boolean> {
  try {
    const engine = await connect();
    await engine.close();
    return true;
  } catch (error) {
    // No exit: that would only restart the unit
    console.error(`The Pi engine service cannot be reached or started: ${errorMessage(error)}`);
    return false;
  }
}

function reportReady(systemdNotifySocket: string | undefined): void {
  console.error("The Pi engine service is up");
  if (systemdNotifySocket === undefined) return;
  Bun.spawnSync(["systemd-notify", "--ready"], { env: { ...process.env, NOTIFY_SOCKET: systemdNotifySocket } });
}
