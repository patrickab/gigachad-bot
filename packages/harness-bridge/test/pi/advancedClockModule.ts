// A service module for `runHooks.test.ts`, loaded into the Pi service as an extra module: one method moves the service's
// `Date.now` forward, so a grace period of minutes passes at once.
import type { ServiceModule } from "../../src/pi/service/server";

export const ADVANCE_CLOCK_METHOD = "test.advanceClock";

const registerAdvancedClock: ServiceModule = (service) => {
  const realNow = Date.now;
  let advancedMs = 0;
  Date.now = () => realNow() + advancedMs;
  service.registerMethod(ADVANCE_CLOCK_METHOD, (input: { milliseconds: number }) => {
    advancedMs += input.milliseconds;
    return null;
  });
};

export default registerAdvancedClock;
