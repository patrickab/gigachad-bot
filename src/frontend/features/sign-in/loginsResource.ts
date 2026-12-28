// The logins all views share, one resource per kind. No event announces a change: whoever signs in or out refreshes the kind.
import { fetchLogins, resourceFamily } from "@/lib/client"

export const loginsResource = resourceFamily(fetchLogins)

/** `provider:anthropic` is one of the kind `provider`. */
export const loginsResourceFor = (login: string) => loginsResource(login.split(":", 1)[0])
