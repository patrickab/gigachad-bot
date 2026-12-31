// What agents may use of the owner's password managers, for logins with host access. Only references travel, never a secret.
import type { components } from "../generated/openapi"
import { apiClient, dataOf } from "../http/request"

export type VaultAccessEntry = components["schemas"]["VaultAccessEntry"]

export function fetchVaultAccess(): Promise<VaultAccessEntry[]> {
  return dataOf(apiClient.GET("/api/vault-access"))
}

export function saveAllowedSecret(name: string, reference: string): Promise<void> {
  return dataOf(apiClient.PUT("/api/vault-access/secrets", { body: { name, reference } }))
}

export function savePasskeyAccess(site: string, isAlwaysAllowed: boolean): Promise<void> {
  return dataOf(apiClient.PUT("/api/vault-access/passkeys", { body: { site, isAlwaysAllowed } }))
}

/** Take the entry from agents on every host; the password manager keeps its item. */
export function removeVaultAccess({ kind, name }: VaultAccessEntry): Promise<void> {
  return dataOf(apiClient.POST("/api/vault-access/remove", { body: { kind, name } }))
}
