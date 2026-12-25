// The wait of the service's long polls (`toolHooks.next`, `stepHooks.next`, `runUsage.next`): a poll waits until what
// it asks for changes, but never longer than `LONG_POLL_MS`, so a poll of a closed connection ends within that bound.

const LONG_POLL_MS = 10_000;

export class LongPollWaiters {
  private waiters: (() => void)[] = [];

  /** Resolves at the next `wakeAll` or after `LONG_POLL_MS`. */
  wait(): Promise<void> {
    const woken = Promise.withResolvers<void>();
    this.waiters.push(woken.resolve);
    const timeout = setTimeout(woken.resolve, LONG_POLL_MS);
    return woken.promise.finally(() => {
      clearTimeout(timeout);
      this.waiters = this.waiters.filter((wake) => wake !== woken.resolve);
    });
  }

  wakeAll(): void {
    for (const wake of this.waiters.splice(0)) wake();
  }
}
