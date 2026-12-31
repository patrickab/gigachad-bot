// Hears which threads changed, for the lists of sessions.
import { isThreadSocketOpen, observeThreadSocket, type SocketObserver } from "../streams/threadSocket"
import { backendConfigResource } from "./resources"

/** Hold the thread socket for `observer`, whose `onOpen` says that changes may have gone unheard. Returns the stop. */
export function observeThreadChanges(observer: Required<Pick<SocketObserver, "onThreadsChanged" | "onOpen">>): () => void {
  let stopObserving: (() => void) | null = null
  const followHostAccess = () => {
    // Followed, never loaded here: a load without a time bound would keep a hung startup read alive
    const config = backendConfigResource.get()
    if (!config) return
    // The backend refuses the socket to every other login: it would reconnect forever and show the app as reconnecting
    if (!config.host_access) {
      stopObserving?.()
      stopObserving = null
      return
    }
    stopObserving ??= observeThreadSocket(observer, { hold: true })
  }
  const stopFollowing = backendConfigResource.subscribe(() => {
    const wasObserving = stopObserving !== null
    followHostAccess()
    // A thread's own subscription may have opened the socket already: no open follows
    if (!wasObserving && stopObserving && isThreadSocketOpen()) observer.onOpen()
  })
  followHostAccess()
  return () => {
    stopFollowing()
    stopObserving?.()
  }
}
