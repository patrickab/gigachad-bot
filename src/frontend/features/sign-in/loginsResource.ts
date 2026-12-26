// The logins as every view shares them, one resource per kind. No event announces a change: views read again as they mount,
// and whoever signs in or out refreshes the kind.
import { fetchLogins, resourceFamily } from "@/lib/client"

export const loginsResource = resourceFamily(fetchLogins)

/** The logins of the kind `login` belongs to: `provider:anthropic` is one of `provider`. */
export const loginsBeside = (login: string) => loginsResource(login.split(":", 1)[0])
