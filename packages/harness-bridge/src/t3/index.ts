// Entry `harness-bridge/t3`: connects to a local t3 fork server and answers it as the contract's `Engine`.
// Provides `connectT3` only; no t3 type appears in its signature. The consumer passes the URL and the one service
// token: the bridge reads no env or config of its own.
import type { Engine } from "harness-bridge";

import { T3Engine } from "./engine";
import { translatingWireErrors } from "./errors";
import { openWire } from "./wire";

/** Rejects `unauthorized` for a refused token and `unavailable` for a server that cannot be reached. */
export async function connectT3(options: { url: string; token: string }): Promise<Engine> {
  const wire = await translatingWireErrors(openWire(options));
  return new T3Engine(wire);
}
