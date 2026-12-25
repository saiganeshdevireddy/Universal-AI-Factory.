import { FormEvent, useState } from 'react'
import { AlertCircle, ArrowRight, Command, LockKeyhole, Mail } from 'lucide-react'
import { supabase, supabaseConfigured } from './lib/supabase'

export function AuthScreen() {
  const [mode, setMode] = useState<'login' | 'signup'>('login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [displayName, setDisplayName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (!supabase) return
    setBusy(true); setError(''); setMessage('')
    try {
      if (mode === 'login') {
        const { error: authError } = await supabase.auth.signInWithPassword({ email, password })
        if (authError) throw authError
      } else {
        const { data, error: authError } = await supabase.auth.signUp({ email, password, options: { data: { display_name: displayName.trim() || undefined } } })
        if (authError) throw authError
        if (!data.session) setMessage('Check your email to confirm your account, then sign in.')
      }
    } catch (authError) {
      setError(authError instanceof Error ? authError.message : 'Authentication failed. Please try again.')
    } finally { setBusy(false) }
  }

  return <main className="auth-shell"><div className="auth-card"><div className="auth-brand"><div className="brand-mark"><Command size={20}/></div><div><strong>factory<span>.</span></strong><small>UNIVERSAL AI</small></div></div><div className="auth-heading"><div className="eyebrow">YOUR AI WORKSPACE</div><h1>{mode === 'login' ? 'Welcome back' : 'Create your account'}</h1><p>{mode === 'login' ? 'Sign in to open your workspace.' : 'Start by creating a secure workspace account.'}</p></div>{!supabaseConfigured && <div className="auth-alert" role="alert"><AlertCircle size={17}/><span>Supabase is not configured. Add <code>VITE_SUPABASE_URL</code> and <code>VITE_SUPABASE_ANON_KEY</code> to <code>frontend/.env</code>, then restart Vite.</span></div>}{error && <div className="auth-alert error" role="alert"><AlertCircle size={17}/><span>{error}</span></div>}{message && <div className="auth-message" role="status">{message}</div>}<form className="auth-form" onSubmit={submit}>{mode === 'signup' && <label>Display name<div className="auth-input"><input autoComplete="name" value={displayName} onChange={event => setDisplayName(event.target.value)} placeholder="Your name"/></div></label>}<label>Email address<div className="auth-input"><Mail size={16}/><input required type="email" autoComplete="email" value={email} onChange={event => setEmail(event.target.value)} placeholder="you@example.com"/></div></label><label>Password<div className="auth-input"><LockKeyhole size={16}/><input required type="password" autoComplete={mode === 'login' ? 'current-password' : 'new-password'} minLength={6} value={password} onChange={event => setPassword(event.target.value)} placeholder="At least 6 characters"/></div></label><button className="primary-button auth-submit" disabled={busy || !supabaseConfigured}>{busy ? 'Please wait…' : mode === 'login' ? 'Sign in' : 'Create account'} {!busy && <ArrowRight size={16}/>}</button></form><p className="auth-switch">{mode === 'login' ? 'New to Universal AI Factory?' : 'Already have an account?'} <button onClick={() => { setMode(mode === 'login' ? 'signup' : 'login'); setError(''); setMessage('') }}>{mode === 'login' ? 'Create an account' : 'Sign in'}</button></p><p className="auth-security">Your session is managed by Supabase Auth. Project data is requested through the authenticated API.</p></div></main>
}
