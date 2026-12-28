// The wait of the service's long polls: until something they ask for changes, and never longer than `LONG_POLL_MS`, so
// one of a closed connection ends too.

const LONG_POLL_MS = 10_000;

export class LongPollWaiters {
  private waiters: (() => void)[] = [];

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
