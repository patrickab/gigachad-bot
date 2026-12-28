// Calls to sign in to and out of every service that needs a login, for logins with host access.
// A refusal's text can be shown as it is.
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

/** The state of a running sign-in; no event announces a change, so ask again. */
export async function fetchSignIn(flow: string, signal?: AbortSignal): Promise<SignInFlow> {
  return dataOf(apiClient.GET("/api/logins/sign-in/{flow}", { params: { path: { flow } }, signal }))
}

/** Answer an open question; rejects with ApiError 409 when it is no longer open. */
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
