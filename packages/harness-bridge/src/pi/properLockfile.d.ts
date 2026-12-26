// The part of `proper-lockfile` that `mcpAuthFile.ts` uses: the package ships no types.
declare module "proper-lockfile" {
  type LockOptions = {
    /** Default true: the file must exist, and symlinks to it share its lock. */
    realpath?: boolean;
    /** Age in ms after which a lock its holder stopped renewing is taken over; default 10 000. */
    stale?: number;
    retries?: { retries: number; factor: number; minTimeout: number; maxTimeout: number };
    /** The default throws from a timer. */
    onCompromised?: (error: Error) => void;
  };

  const lockfile: { lock(path: string, options?: LockOptions): Promise<() => Promise<void>> };
  export default lockfile;
}
