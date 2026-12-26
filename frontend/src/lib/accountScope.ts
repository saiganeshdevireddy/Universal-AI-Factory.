export type AccountScope = { userId: string; signal: AbortSignal }

let current: { scope: AccountScope; controller: AbortController; token: string } | null = null

export function setActiveSession(session: { user: { id: string }; access_token: string } | null) {
  if (session && current?.scope.userId === session.user.id) {
    current.token = session.access_token
    return
  }
  current?.controller.abort()
  current = null
  if (session) {
    const controller = new AbortController()
    current = { scope: { userId: session.user.id, signal: controller.signal }, controller, token: session.access_token }
  }
}

export function accountForToken(token: string): AccountScope {
  if (!current || !token || current.token !== token) throw new Error('Your session changed. Please try again.')
  return current.scope
}

export function isCurrentAccount(scope: AccountScope): boolean {
  return current?.scope === scope && !scope.signal.aborted
}

export function isActiveUser(userId: string): boolean {
  return current?.scope.userId === userId
}

export function requestSignal(scope: AccountScope, signal?: AbortSignal | null): { signal: AbortSignal; dispose: () => void } {
  if (!signal) return { signal: scope.signal, dispose: () => {} }
  const controller = new AbortController()
  const dispose = () => {
    scope.signal.removeEventListener('abort', abort)
    signal.removeEventListener('abort', abort)
  }
  const abort = () => { dispose(); controller.abort() }
  if (scope.signal.aborted || signal.aborted) abort()
  else {
    scope.signal.addEventListener('abort', abort, { once: true })
    signal.addEventListener('abort', abort, { once: true })
  }
  return { signal: controller.signal, dispose }
}
