// The sign-in flow for everything that needs a login (contract sign-in). Host-access logins only.
// - Typed by the backend's schema through `apiClient`; a refusal's text is meant to be shown as it is
// - The state of a running sign-in is asked for, about once a second: no event announces it
import type { components } from "../generated/openapi"
import { apiClient, dataOf } from "../http/request"

export type Login = components["schemas"]["Login"]
export type LoginMethod = Login["methods"][number]["method"]
export type SignInFlow = components["schemas"]["SignInFlow"]
export type SignInQuestion = NonNullable<SignInFlow["question"]>

/** What can be signed in to, of one `kind` such as `provider`. */
export async function fetchLogins(kind: string, signal?: AbortSignal): Promise<Login[]> {
  return dataOf(apiClient.GET("/api/logins", { params: { query: { kind } }, signal }))
}

/** Start a sign-in, which cancels a running one of the same login. It asks nothing yet: read it again for its questions. */
export async function startSignIn(login: string, method: LoginMethod): Promise<SignInFlow> {
  return dataOf(apiClient.POST("/api/logins/sign-in", { body: { login, method } }))
}

export async function fetchSignIn(flow: string, signal?: AbortSignal): Promise<SignInFlow> {
  return dataOf(apiClient.GET("/api/logins/sign-in/{flow}", { params: { path: { flow } }, signal }))
}

/** Answer an open question; 409 when it is no longer open, e.g. as the browser's callback came first. */
export async function answerSignIn(flow: string, question: string, value: string): Promise<void> {
  await dataOf(apiClient.POST("/api/logins/sign-in/{flow}/answer", { params: { path: { flow } }, body: { question, value } }))
}

/** Resolves once the sign-in has ended; one cancelled at the last moment can still be `done`. */
export async function cancelSignIn(flow: string): Promise<void> {
  await dataOf(apiClient.DELETE("/api/logins/sign-in/{flow}", { params: { path: { flow } } }))
}

export async function signOut(login: string): Promise<void> {
  await dataOf(apiClient.POST("/api/logins/sign-out", { body: { login } }))
}
