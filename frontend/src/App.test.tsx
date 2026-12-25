import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import App from './App'

afterEach(() => { cleanup(); vi.restoreAllMocks() })

describe('dashboard navigation and interactions', () => {
  it('renders overview and navigates to the model generator', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, json: async () => ({ service: 'test', api_version: 'v1', integrations: { supabase: 'not_configured', ai_generation: 'not_implemented' } }) }))
    render(<App />)
    expect(screen.getByRole('heading', { name: /good morning/i })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    expect(screen.getByRole('heading', { name: /ai model generator/i })).toBeInTheDocument()
    expect(screen.getByText(/provider connection needed/i)).toBeInTheDocument()
  })

  it('creates a local project and shows the updated workspace', () => {
    localStorage.clear()
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('offline')))
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: /projects/i }))
    fireEvent.click(screen.getByRole('button', { name: /new project/i }))
    fireEvent.change(screen.getByLabelText(/project name/i), { target: { value: 'Test workspace' } })
    fireEvent.click(screen.getByRole('button', { name: /create project/i }))
    expect(screen.getByRole('heading', { name: 'Test workspace' })).toBeInTheDocument()
    expect(localStorage.getItem('uaf-projects')).toContain('Test workspace')
  })
})
