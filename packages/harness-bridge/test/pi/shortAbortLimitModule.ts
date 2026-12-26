// A service module for `stuckInterrupt.test.ts`, loaded into the Pi service as an extra module: the timer of
// `ABORT_SETTLE_LIMIT_MS` fires after `SHORT_LIMIT_MS`.
import { ABORT_SETTLE_LIMIT_MS } from "../../src/pi/service/liveSession";
import type { ServiceModule } from "../../src/pi/service/server";

const SHORT_LIMIT_MS = 1_000;

const registerShortAbortLimit: ServiceModule = () => {
  const realSetTimeout = globalThis.setTimeout;
  globalThis.setTimeout = ((handler: () => void, delayMs?: number) =>
    realSetTimeout(handler, delayMs === ABORT_SETTLE_LIMIT_MS ? SHORT_LIMIT_MS : delayMs)) as typeof setTimeout;
};

export default registerShortAbortLimit;
