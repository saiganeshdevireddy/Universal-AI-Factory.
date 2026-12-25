const baseUrl = import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000'

export type ApiStatus = { service: string; api_version: string; integrations: { supabase: string; ai_generation: string } }

export async function getApiStatus(): Promise<ApiStatus> {
  const response = await fetch(`${baseUrl}/api/v1/status`)
  if (!response.ok) throw new Error(`API returned ${response.status}`)
  return response.json() as Promise<ApiStatus>
}
