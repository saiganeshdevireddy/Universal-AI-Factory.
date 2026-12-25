const baseUrl = import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000'

export type ApiStatus = { service: string; api_version: string; integrations: { supabase: string; ai_generation: string } }

export async function getApiStatus(): Promise<ApiStatus> {
  const response = await fetch(`${baseUrl}/api/v1/status`)
  if (!response.ok) throw new Error(`API returned ${response.status}`)
  return response.json() as Promise<ApiStatus>
}

export type Project = {
  id: string
  owner_id: string
  name: string
  description: string
  project_type: 'application' | 'model' | 'agent'
  created_at: string
  updated_at: string
}
export type ProjectInput = Pick<Project, 'name' | 'description' | 'project_type'>

async function projectRequest<T>(path: string, accessToken: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(`${baseUrl}/api/v1/projects${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${accessToken}`, ...init.headers },
  })
  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try {
      const body = await response.json() as { error?: { message?: string } }
      message = body.error?.message ?? message
    } catch { /* Keep the status-based message if there is no JSON error body. */ }
    throw new Error(message)
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

export const listProjects = (token: string) => projectRequest<Project[]>('', token)
export const createProject = (token: string, input: ProjectInput) => projectRequest<Project>('', token, { method: 'POST', body: JSON.stringify(input) })
export const getProject = (token: string, id: string) => projectRequest<Project>(`/${encodeURIComponent(id)}`, token)
export const updateProject = (token: string, id: string, input: ProjectInput) => projectRequest<Project>(`/${encodeURIComponent(id)}`, token, { method: 'PUT', body: JSON.stringify(input) })
export const deleteProject = (token: string, id: string) => projectRequest<void>(`/${encodeURIComponent(id)}`, token, { method: 'DELETE' })
