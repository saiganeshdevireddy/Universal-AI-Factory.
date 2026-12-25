import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { Session } from '@supabase/supabase-js'
import App from './App'

const authMocks = vi.hoisted(() => ({
  getSession: vi.fn(), signInWithPassword: vi.fn(), signUp: vi.fn(), signOut: vi.fn(), onAuthStateChange: vi.fn(),
}))
vi.mock('./lib/supabase', () => ({ supabase: { auth: authMocks }, supabaseConfigured: true }))

const session = { access_token: 'test-access-token', token_type: 'bearer', expires_in: 3600, expires_at: 9999999999, refresh_token: 'refresh', user: { id: 'user-1', app_metadata: {}, user_metadata: { display_name: 'Avery Example' }, aud: 'authenticated', created_at: '2025-01-01', email: 'avery@example.test' } } as Session
const json = (body: unknown, status = 200) => ({ ok: status >= 200 && status < 300, status, json: async () => JSON.parse(JSON.stringify(body)) as unknown })

beforeEach(() => {
  authMocks.getSession.mockResolvedValue({ data: { session: null }, error: null })
  authMocks.signInWithPassword.mockResolvedValue({ data: { session }, error: null })
  authMocks.signUp.mockResolvedValue({ data: { session: null }, error: null })
  authMocks.signOut.mockResolvedValue({ error: null })
  authMocks.onAuthStateChange.mockReturnValue({ data: { subscription: { unsubscribe: vi.fn() } } })
})
afterEach(() => { cleanup(); vi.restoreAllMocks() })

describe('authentication and protected dashboard', () => {
  it('keeps dashboard pages protected when signed out', async () => {
    render(<App />)
    expect(await screen.findByRole('heading', { name: /welcome back/i })).toBeInTheDocument()
    expect(screen.queryByRole('navigation', { name: /main navigation/i })).not.toBeInTheDocument()
  })

  it('offers sign-up and submits login through Supabase Auth', async () => {
    render(<App />)
    await screen.findByRole('heading', { name: /welcome back/i })
    fireEvent.change(screen.getByLabelText(/email address/i), { target: { value: 'avery@example.test' } })
    fireEvent.change(screen.getByLabelText(/password/i), { target: { value: 'test-password' } })
    fireEvent.click(screen.getByRole('button', { name: /sign in/i }))
    await waitFor(() => expect(authMocks.signInWithPassword).toHaveBeenCalledWith({ email: 'avery@example.test', password: 'test-password' }))
    fireEvent.click(screen.getByRole('button', { name: /create an account/i }))
    expect(screen.getByRole('heading', { name: /create your account/i })).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText(/display name/i), { target: { value: 'Avery Example' } })
    fireEvent.change(screen.getByLabelText(/email address/i), { target: { value: 'avery@example.test' } })
    fireEvent.change(screen.getByLabelText(/password/i), { target: { value: 'test-password' } })
    fireEvent.click(screen.getByRole('button', { name: /create account/i }))
    await waitFor(() => expect(authMocks.signUp).toHaveBeenCalledWith(expect.objectContaining({ email: 'avery@example.test', password: 'test-password' })))
  })

  it('restores a session and shows the real account without placeholder data', async () => {
    authMocks.getSession.mockResolvedValue({ data: { session }, error: null })
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => String(input).includes('/api/v1/status')
      ? json({ service: 'test', api_version: 'v1', integrations: { supabase: 'configured', ai_generation: 'not_implemented' } })
      : json([])))
    render(<App />)
    expect(await screen.findByRole('heading', { name: /welcome, avery/i })).toBeInTheDocument()
    expect(screen.getByText('avery@example.test')).toBeInTheDocument()
    expect(screen.queryByText(/jordan davis|AI credits renew|0 \/ 100/i)).not.toBeInTheDocument()
    expect(screen.getByText(/no projects yet/i)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /sign out/i }))
    expect(await screen.findByRole('heading', { name: /welcome back/i })).toBeInTheDocument()
    expect(authMocks.signOut).toHaveBeenCalled()
  })
})

describe('persistent project workspace', () => {
  it('creates, edits and deletes projects through authenticated API requests', async () => {
    authMocks.getSession.mockResolvedValue({ data: { session }, error: null })
    const projects: Record<string, unknown>[] = []
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      if (url.endsWith('/api/v1/status')) return json({ service: 'test', api_version: 'v1', integrations: { supabase: 'configured', ai_generation: 'not_implemented' } })
      if (url.endsWith('/api/v1/projects') && method === 'GET') return json(projects)
      if (url.endsWith('/api/v1/projects') && method === 'POST') {
        const inputProject = JSON.parse(String(init?.body)) as Record<string, unknown>
        const project = { id: 'project-1', owner_id: 'user-1', ...inputProject, created_at: '2025-01-01T00:00:00Z', updated_at: '2025-01-01T00:00:00Z' }
        projects.push(project); return json(project, 201)
      }
      if (url.endsWith('/api/v1/projects/project-1') && method === 'GET') return json(projects[0] ?? {}, projects.length ? 200 : 404)
      if (url.endsWith('/api/v1/projects/project-1') && method === 'PUT') {
        const updated = { ...projects[0], ...JSON.parse(String(init?.body)), updated_at: '2025-02-01T00:00:00Z' }
        projects[0] = updated; return json(updated)
      }
      if (url.endsWith('/api/v1/projects/project-1') && method === 'DELETE') { projects.splice(0); return { ok: true, status: 204, json: async () => undefined } }
      return json({ error: { message: 'not found' } }, 404)
    })
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    fireEvent.click(screen.getByRole('button', { name: /^projects$/i }))
    fireEvent.click(await screen.findByRole('button', { name: /new project/i }))
    fireEvent.change(screen.getByLabelText(/project name/i), { target: { value: 'My model project' } })
    fireEvent.change(screen.getByLabelText(/description/i), { target: { value: 'First project' } })
    fireEvent.click(screen.getByRole('button', { name: /create project/i }))
    expect(await screen.findByRole('heading', { name: 'My model project' })).toBeInTheDocument()
    expect(fetchMock.mock.calls.some(([url, init]) => String(url).includes('/api/v1/projects') && (init as RequestInit)?.headers && JSON.stringify((init as RequestInit).headers).includes('test-access-token'))).toBe(true)

    fireEvent.click(screen.getByRole('button', { name: /my model project/i }))
    fireEvent.click(await screen.findByRole('button', { name: /edit project/i }))
    fireEvent.change(screen.getByLabelText('Project name'), { target: { value: 'Updated model project' } })
    fireEvent.click(screen.getByRole('button', { name: /save changes/i }))
    expect(await screen.findByRole('heading', { name: 'Updated model project' })).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /delete project/i }))
    fireEvent.click(screen.getByRole('button', { name: /confirm delete/i }))
    expect(await screen.findByText(/no projects yet/i)).toBeInTheDocument()
    expect(fetchMock.mock.calls.some(([url, init]) => String(url).includes('/project-1') && (init as RequestInit)?.method === 'DELETE')).toBe(true)
  })
})
