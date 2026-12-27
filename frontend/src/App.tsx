import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react'
import type { Session, User } from '@supabase/supabase-js'
import { Activity, Boxes, BrainCircuit, ChartNoAxesCombined, ChevronDown, CircleHelp, Cloud, Command, Database, FileCode2, FlaskConical, FolderKanban, Gauge, Layers3, LayoutDashboard, LogOut, Menu, Plus, Search, Settings, ShieldCheck, Sparkles, Workflow, X } from 'lucide-react'
import { AuthScreen } from './AuthScreen'
import { createProject, deleteProject, getApiStatus, getProject, listProjects, updateProject, type ApiStatus, type Project, type ProjectInput } from './lib/api'
import { supabase } from './lib/supabase'
import { isActiveUser, setActiveSession } from './lib/accountScope'
import { ModelGeneratorPage } from './ModelGeneratorPage'
import { ModelAnalyzerPage } from './ModelAnalyzerPage'
import { DatasetManagerPage } from './DatasetManagerPage'
import type { DatasetPreview } from './lib/api'
import type { SessionDataset } from './lib/datasetCatalog'
import type { TrainingResult } from './lib/api'

type Page = 'Overview' | 'Projects' | 'AI Model Generator' | 'AI Application Generator' | 'Model Analyzer' | 'Dataset Manager' | 'Training Center' | 'Agent Manager' | 'Settings'
const navigation: { label: Page; icon: typeof LayoutDashboard; group: string }[] = [
  { label: 'Overview', icon: LayoutDashboard, group: 'WORKSPACE' }, { label: 'Projects', icon: FolderKanban, group: 'WORKSPACE' },
  { label: 'AI Model Generator', icon: BrainCircuit, group: 'BUILD' }, { label: 'AI Application Generator', icon: FileCode2, group: 'BUILD' },
  { label: 'Model Analyzer', icon: ChartNoAxesCombined, group: 'BUILD' }, { label: 'Dataset Manager', icon: Database, group: 'BUILD' },
  { label: 'Training Center', icon: FlaskConical, group: 'BUILD' }, { label: 'Agent Manager', icon: Workflow, group: 'BUILD' }, { label: 'Settings', icon: Settings, group: 'PREFERENCES' },
]
const pageCopy: Record<Exclude<Page, 'Overview' | 'Projects' | 'Settings'>, { subtitle: string; icon: typeof BrainCircuit; fields: string[] }> = {
  'AI Model Generator': { subtitle: 'Configure a model project and connect a provider when integrations are enabled.', icon: BrainCircuit, fields: ['Model name', 'Model objective', 'Provider'] },
  'AI Application Generator': { subtitle: 'Describe the application you want to plan and build.', icon: FileCode2, fields: ['Application name', 'What should it do?', 'Preferred framework'] },
  'Model Analyzer': { subtitle: 'Prepare an analysis request for a connected model artifact.', icon: ChartNoAxesCombined, fields: ['Model or artifact reference', 'Evaluation question'] },
  'Dataset Manager': { subtitle: 'Organize dataset metadata and prepare a secure storage connection.', icon: Database, fields: ['Dataset name', 'Description'] },
  'Training Center': { subtitle: 'Set up a training run after a model provider is configured.', icon: FlaskConical, fields: ['Training run name', 'Dataset reference', 'Objective'] },
  'Agent Manager': { subtitle: 'Plan an agent workspace; tool execution is not connected yet.', icon: Workflow, fields: ['Agent name', 'Purpose', 'Tools needed'] },
}

export default function App() {
  const [session, setSession] = useState<Session | null>(null)
  const [authReady, setAuthReady] = useState(false)
  useEffect(() => {
    if (!supabase) { setAuthReady(true); return }
    let mounted = true
    let authEventReceived = false
    const accept = (next: Session | null) => { setActiveSession(next); setSession(next) }
    void supabase.auth.getSession().then(({ data, error }) => {
      if (mounted) { if (!authEventReceived) accept(error ? null : data.session); setAuthReady(true) }
    }).catch(() => { if (mounted) { if (!authEventReceived) accept(null); setAuthReady(true) } })
    const { data: { subscription } } = supabase.auth.onAuthStateChange((_event, nextSession) => { if (mounted) { authEventReceived = true; accept(nextSession) } })
    return () => { mounted = false; subscription.unsubscribe(); setActiveSession(null) }
  }, [])
  if (!authReady) return <div className="auth-loading" role="status">Restoring your secure session…</div>
  if (!session) return <AuthScreen />
  return <Dashboard key={session.user.id} session={session} user={session.user} onSignOut={async () => { await supabase?.auth.signOut(); if (isActiveUser(session.user.id)) { setActiveSession(null); setSession(null) } }} />
}

function Dashboard({ session, user, onSignOut }: { session: Session; user: User; onSignOut: () => Promise<void> }) {
  const [page, setPage] = useState<Page>('Overview')
  const [latestTraining, setLatestTraining] = useState<TrainingResult | null>(null)
  const trainingGeneration = useRef(0)
  const [datasets, setDatasets] = useState<SessionDataset[]>([])
  const [trainingDatasetId, setTrainingDatasetId] = useState<string | null>(null)
  const addDataset = useCallback((preview: DatasetPreview) => {
    setDatasets(current => [{ preview, unavailable: false }, ...current.filter(item => item.preview.dataset_id !== preview.dataset_id)])
  }, [])
  const markDatasetUnavailable = useCallback((id: string) => {
    setDatasets(current => current.map(item => item.preview.dataset_id === id ? { ...item, unavailable: true } : item))
  }, [])
  const removeDataset = useCallback((id: string) => {
    setDatasets(current => current.filter(item => item.preview.dataset_id !== id))
  }, [])
  const [projects, setProjects] = useState<Project[]>([])
  const [projectsLoading, setProjectsLoading] = useState(true)
  const [projectsError, setProjectsError] = useState('')
  const [api, setApi] = useState<ApiStatus | null>(null)
  const [apiError, setApiError] = useState(false)
  const [mobileNav, setMobileNav] = useState(false)
  const [query, setQuery] = useState('')
  const [notice, setNotice] = useState('')
  const [projectForm, setProjectForm] = useState(false)
  const [projectName, setProjectName] = useState('')
  const [projectDescription, setProjectDescription] = useState('')
  const [projectType, setProjectType] = useState<ProjectInput['project_type']>('application')
  const [saving, setSaving] = useState(false)
  const [selectedProject, setSelectedProject] = useState<Project | null>(null)
  const [projectDetailLoading, setProjectDetailLoading] = useState(false)
  const [editing, setEditing] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [editName, setEditName] = useState('')
  const [editDescription, setEditDescription] = useState('')
  const [editType, setEditType] = useState<ProjectInput['project_type']>('application')
  const groups = [...new Set(navigation.map(item => item.group))]
  const displayName = String(user.user_metadata?.display_name ?? user.user_metadata?.full_name ?? user.email ?? 'Workspace')
  const initials = displayName.split(/\s+|@|\./).filter(Boolean).slice(0, 2).map(part => part[0]?.toUpperCase()).join('') || 'U'
  const filteredProjects = useMemo(() => projects.filter(project => `${project.name} ${project.project_type}`.toLowerCase().includes(query.toLowerCase())), [projects, query])

  async function refreshProjects() {
    setProjectsLoading(true); setProjectsError('')
    try { setProjects(await listProjects(session.access_token)) }
    catch (error) { setProjectsError(error instanceof Error ? error.message : 'Projects could not be loaded.') }
    finally { setProjectsLoading(false) }
  }
  useEffect(() => { void refreshProjects() }, [session.access_token])
  useEffect(() => { getApiStatus().then(setApi).catch(() => setApiError(true)) }, [])

  const navigate = (next: Page) => { setTrainingDatasetId(null); setPage(next); setMobileNav(false); setNotice(''); setSelectedProject(null); setEditing(false); setConfirmDelete(false) }
  async function handleCreate(event: FormEvent) {
    event.preventDefault()
    if (!projectName.trim()) return
    setSaving(true); setProjectsError('')
    try {
      const project = await createProject(session.access_token, { name: projectName.trim(), description: projectDescription.trim(), project_type: projectType })
      setProjects(current => [project, ...current]); setProjectName(''); setProjectDescription(''); setProjectType('application'); setProjectForm(false); setNotice('Project created.')
    } catch (error) { setProjectsError(error instanceof Error ? error.message : 'Project could not be created.') }
    finally { setSaving(false) }
  }
  async function openProject(project: Project) {
    setSelectedProject(project); setEditing(false); setConfirmDelete(false); setEditName(project.name); setEditDescription(project.description); setEditType(project.project_type)
    setProjectDetailLoading(true)
    try {
      const details = await getProject(session.access_token, project.id)
      setSelectedProject(details); setEditName(details.name); setEditDescription(details.description); setEditType(details.project_type)
    } catch (error) { setProjectsError(error instanceof Error ? error.message : 'Project details could not be loaded.') }
    finally { setProjectDetailLoading(false) }
  }
  async function handleUpdate(event: FormEvent) {
    event.preventDefault()
    if (!selectedProject || !editName.trim()) return
    setSaving(true); setProjectsError('')
    try {
      const updated = await updateProject(session.access_token, selectedProject.id, { name: editName.trim(), description: editDescription.trim(), project_type: editType })
      setProjects(current => current.map(project => project.id === updated.id ? updated : project)); setSelectedProject(updated); setEditing(false); setNotice('Project updated.')
    } catch (error) { setProjectsError(error instanceof Error ? error.message : 'Project could not be updated.') }
    finally { setSaving(false) }
  }
  async function handleDelete() {
    if (!selectedProject) return
    setSaving(true); setProjectsError('')
    try {
      await deleteProject(session.access_token, selectedProject.id)
      setProjects(current => current.filter(project => project.id !== selectedProject.id)); setSelectedProject(null); setConfirmDelete(false); setNotice('Project deleted.')
    } catch (error) { setProjectsError(error instanceof Error ? error.message : 'Project could not be deleted.') }
    finally { setSaving(false) }
  }

  return <div className="app-shell">
    <aside className={`sidebar ${mobileNav ? 'sidebar-open' : ''}`}>
      <div className="brand"><div className="brand-mark"><Command size={20}/></div><div><strong>factory<span>.</span></strong><small>UNIVERSAL AI</small></div><button className="icon-button close-nav" onClick={() => setMobileNav(false)} aria-label="Close navigation"><X size={18}/></button></div>
      <div className="workspace-select"><div className="workspace-icon">{initials.slice(0, 1)}</div><span><strong>{displayName.length > 22 ? `${displayName.slice(0, 21)}…` : displayName}</strong><small>Personal workspace</small></span></div>
      <nav aria-label="Main navigation">{groups.map(group => <section className="nav-group" key={group}><p>{group}</p>{navigation.filter(item => item.group === group).map(({ label, icon: Icon }) => <button key={label} className={`nav-item ${page === label ? 'active' : ''}`} onClick={() => navigate(label)}><Icon size={17}/><span>{label}</span>{label === 'Training Center' && <span className="soon-dot"/>}</button>)}</section>)}</nav>
      <div className="sidebar-bottom"><button className="help-link" onClick={() => setNotice('Help center is not connected yet. See the repository README for setup guidance.')}><CircleHelp size={17}/> Help center <span>↗</span></button><div className="user-card"><div className="avatar">{initials}</div><span><strong>{displayName}</strong><small>{user.email ?? 'Authenticated account'}</small></span><button className="icon-button" onClick={() => void onSignOut()} aria-label="Sign out" title="Sign out"><LogOut size={16}/></button></div></div>
    </aside>
    {mobileNav && <button className="scrim" aria-label="Close navigation overlay" onClick={() => setMobileNav(false)}/>}
    <main className="main-area"><header className="topbar"><div className="crumb"><button className="icon-button mobile-menu" onClick={() => setMobileNav(true)} aria-label="Open navigation"><Menu size={19}/></button><span>Workspace</span><b>/</b><strong>{page}</strong></div><div className="top-actions"><label className="searchbox"><Search size={16}/><input aria-label="Search projects" placeholder="Search projects..." value={query} onChange={event => setQuery(event.target.value)}/><kbd>⌘ K</kbd></label><span className="top-divider"/><button className="icon-button help-top" title="Help" onClick={() => setNotice('Help center is not connected yet.')}><CircleHelp size={18}/></button><button className="avatar small-avatar" onClick={() => navigate('Settings')} aria-label="Open account settings">{initials}</button></div></header>
    <div className="page-content">{notice && <div className="notice" role="status"><span>{notice}</span><button onClick={() => setNotice('')} aria-label="Dismiss notification"><X size={15}/></button></div>}{projectsError && <div className="notice error-notice" role="alert"><span>{projectsError}</span><button onClick={() => setProjectsError('')} aria-label="Dismiss error"><X size={15}/></button></div>}
      {page === 'Overview' && <><div className="welcome-row"><div><div className="eyebrow"><span className="live-dot"/> WORKSPACE OVERVIEW</div><h1>Welcome, {displayName.split(/[ @]/)[0]} <span className="wave">✦</span></h1><p>Here’s what’s happening in your AI workspace today.</p></div><button className="primary-button" onClick={() => { setProjectForm(true); navigate('Projects'); setProjectForm(true) }}><Plus size={17}/> New project</button></div>
        <div className="integration-banner"><div className="banner-icon"><Sparkles size={18}/></div><div><strong>{api?.integrations.ai_generation === 'not_implemented' ? 'AI integrations are not connected yet' : apiError ? 'API connection unavailable' : 'Checking API integration status'}</strong><p>{api?.integrations.ai_generation === 'not_implemented' ? 'Your workspace is ready. Connect a model provider to enable generation, training, and analysis.' : apiError ? 'Start the FastAPI backend to see live integration status.' : 'Checking the backend before you get started.'}</p></div><button onClick={() => navigate('Settings')}>Integration settings <span>→</span></button></div>
        <div className="section-heading"><div><h2>Workspace overview</h2><p>A quick snapshot of your activity</p></div><span className="period-chip">All time <ChevronDown size={14}/></span></div>
        <div className="stats-grid"><Stat icon={FolderKanban} tone="purple" label="Total projects" value={projectsLoading ? '…' : String(projects.length).padStart(2,'0')} foot={projectsError ? 'Project data unavailable' : 'From your account'}/><Stat icon={BrainCircuit} tone="blue" label="AI models" value="—" foot="Provider not connected"/><Stat icon={Activity} tone="green" label="Active deployments" value="—" foot="Deployment integration pending"/><Stat icon={Gauge} tone="orange" label="API status" value={api ? 'Online' : apiError ? 'Offline' : '…'} foot={api ? `Version ${api.api_version}` : 'Backend connection'}/></div>
        <div className="lower-grid"><section className="panel projects-panel"><div className="panel-heading"><div><h2>Recent projects</h2><p>Your latest workspace activity</p></div><button className="text-button" onClick={() => navigate('Projects')}>View all <span>→</span></button></div><div className="project-list">{projectsLoading ? <p className="empty-state" role="status">Loading projects…</p> : projects.slice(0,3).map(project => <ProjectRow key={project.id} project={project} onClick={() => { navigate('Projects'); openProject(project) }}/>)}{!projectsLoading && projects.length === 0 && <p className="empty-state">No projects yet. Create your first project to get started.</p>}</div></section><section className="panel activity-panel"><div className="panel-heading"><div><h2>Quick actions</h2><p>Pick up where you left off</p></div><span className="sparkle-badge"><Sparkles size={15}/></span></div><QuickAction icon={BrainCircuit} color="purple" title="Generate a model" note="Design a new AI model" onClick={() => navigate('AI Model Generator')}/><QuickAction icon={FileCode2} color="blue" title="Build an application" note="Start a new AI app" onClick={() => navigate('AI Application Generator')}/><QuickAction icon={Database} color="green" title="Manage datasets" note="Browse your data assets" onClick={() => navigate('Dataset Manager')}/><p className="action-hint"><ShieldCheck size={14}/> Your projects are scoped to your signed-in account.</p></section></div>
      </>}
      {page === 'Projects' && <><div className="welcome-row"><div><div className="eyebrow">WORKSPACE</div><h1>Project workspace</h1><p>Create and manage your persistent projects.</p></div><button className="primary-button" onClick={() => { setSelectedProject(null); setProjectForm(true) }}><Plus size={17}/> New project</button></div><section className="panel project-workspace"><div className="panel-heading"><div><h2>All projects <span className="count-pill">{projectsLoading ? '…' : projects.length}</span></h2><p>Projects are stored in Supabase and scoped to your account.</p></div></div>{projectsLoading && <p className="empty-state" role="status">Loading projects…</p>}{!projectsLoading && !projectsError && !selectedProject && projects.length === 0 && !projectForm && <div className="empty-state-block"><FolderKanban size={23}/><strong>No projects yet</strong><p>Create a project to see it here.</p><button className="primary-button" onClick={() => setProjectForm(true)}><Plus size={15}/> Create project</button></div>}{projectForm && !selectedProject && <form className="create-project" onSubmit={handleCreate}><h3>Create project</h3><label htmlFor="project-name">Project name</label><input id="project-name" required maxLength={120} value={projectName} onChange={event => setProjectName(event.target.value)} placeholder="e.g. Support assistant"/><label htmlFor="project-description">Description</label><textarea id="project-description" rows={3} maxLength={2000} value={projectDescription} onChange={event => setProjectDescription(event.target.value)} placeholder="What is this project for?"/><label htmlFor="project-type">Project type</label><select id="project-type" value={projectType} onChange={event => setProjectType(event.target.value as ProjectInput['project_type'])}><option value="application">AI application</option><option value="model">AI model</option><option value="agent">Agent</option></select><div className="form-actions"><button className="primary-button" type="submit" disabled={saving}>{saving ? 'Creating…' : 'Create project'}</button><button className="secondary-button" type="button" onClick={() => setProjectForm(false)}>Cancel</button></div></form>}{selectedProject && <div className="project-detail"><button className="text-button" onClick={() => { setSelectedProject(null); setEditing(false); setConfirmDelete(false) }}>← Back to projects</button>{projectDetailLoading && <p className="empty-state" role="status">Loading project details…</p>}{editing ? <form className="create-project" onSubmit={handleUpdate}><h3>Edit project</h3><label htmlFor="edit-project-name">Project name</label><input id="edit-project-name" required maxLength={120} value={editName} onChange={event => setEditName(event.target.value)}/><label htmlFor="edit-project-description">Description</label><textarea id="edit-project-description" rows={4} maxLength={2000} value={editDescription} onChange={event => setEditDescription(event.target.value)}/><label htmlFor="edit-project-type">Project type</label><select id="edit-project-type" value={editType} onChange={event => setEditType(event.target.value as ProjectInput['project_type'])}><option value="application">AI application</option><option value="model">AI model</option><option value="agent">Agent</option></select><div className="form-actions"><button className="primary-button" type="submit" disabled={saving}>{saving ? 'Saving…' : 'Save changes'}</button><button className="secondary-button" type="button" onClick={() => setEditing(false)}>Cancel</button></div></form> : <><div className="project-detail-heading"><div className={`project-art ${projectColor(selectedProject.project_type)}`}><Layers3 size={21}/><span>{projectLabel(selectedProject.project_type)}</span></div><h2>{selectedProject.name}</h2><p>{selectedProject.description || 'No description provided.'}</p><small>Created {new Date(selectedProject.created_at).toLocaleString()}</small></div><div className="project-detail-actions"><button className="primary-button" onClick={() => setEditing(true)}>Edit project</button>{confirmDelete ? <><span className="delete-confirm">Delete this project?</span><button className="danger-button" disabled={saving} onClick={() => void handleDelete()}>{saving ? 'Deleting…' : 'Confirm delete'}</button><button className="secondary-button" onClick={() => setConfirmDelete(false)}>Keep project</button></> : <button className="danger-button" onClick={() => setConfirmDelete(true)}>Delete project</button>}</div></>}</div>}{!projectsLoading && !selectedProject && projects.length > 0 && <div className="project-grid">{filteredProjects.map(project => <button className="project-card" key={project.id} onClick={() => void openProject(project)}><div className={`project-art ${projectColor(project.project_type)}`}><Layers3 size={21}/><span>{projectLabel(project.project_type)}</span></div><h3>{project.name}</h3><p>{project.description || 'No description provided.'}</p><div className="project-card-foot"><span><span className="live-dot"/> Saved</span><span>Open →</span></div></button>)}{filteredProjects.length === 0 && <p className="empty-state">No matching projects. Change the search.</p>}</div>}{projectsError && <button className="secondary-button retry-button" onClick={() => void refreshProjects()}>Retry loading projects</button>}</section></>}
      {page === 'AI Model Generator' ? <ModelGeneratorPage accessToken={session.access_token} onTrainingComplete={setLatestTraining} trainingGeneration={trainingGeneration} datasets={datasets} initialDatasetId={trainingDatasetId} onUploaded={addDataset} onUnavailable={markDatasetUnavailable}/> : page === 'Dataset Manager' ? <DatasetManagerPage accessToken={session.access_token} datasets={datasets} onUploaded={addDataset} onUnavailable={markDatasetUnavailable} onRemove={removeDataset} onUse={id => { navigate('AI Model Generator'); setTrainingDatasetId(id) }}/> : page === 'Model Analyzer' ? <ModelAnalyzerPage training={latestTraining} onGenerate={() => navigate('AI Model Generator')}/> : page in pageCopy && <ToolPage page={page as keyof typeof pageCopy} setNotice={setNotice}/>}
      {page === 'Settings' && <><div className="welcome-row"><div><div className="eyebrow">PREFERENCES</div><h1>Settings</h1><p>Account and connected service status.</p></div><button className="secondary-button" onClick={() => void onSignOut()}><LogOut size={15}/> Sign out</button></div><div className="settings-layout"><section className="panel settings-panel"><div className="panel-heading"><div><h2>Connected services</h2><p>Integration readiness reported by the backend.</p></div></div><div className="setting-row"><div className="setting-icon"><Cloud size={18}/></div><div className="setting-text"><strong>Supabase</strong><small>Authentication, PostgreSQL, and storage</small></div><span className={`status-pill ${api?.integrations.supabase === 'configured' ? 'ready' : 'pending'}`}><i/>{api?.integrations.supabase === 'configured' ? 'Configured' : apiError ? 'API unavailable' : 'Setup required'}</span></div><div className="setting-row"><div className="setting-icon"><Sparkles size={18}/></div><div className="setting-text"><strong>AI provider</strong><small>Model generation and analysis</small></div><span className="status-pill pending"><i/> Not implemented</span></div><div className="setting-row"><div className="setting-icon"><Boxes size={18}/></div><div className="setting-text"><strong>App deployment</strong><small>Application build and hosting</small></div><span className="status-pill pending"><i/> Not implemented</span></div><p className="settings-note">Configure Supabase URL and anon key in the backend and frontend environment files. Never use a service role key in the browser.</p></section><section className="panel settings-panel"><div className="panel-heading"><div><h2>Account</h2><p>Signed-in Supabase Auth account</p></div></div><div className="profile-summary"><div className="avatar profile-avatar">{initials}</div><div><strong>{displayName}</strong><small>{user.email ?? 'Email not provided'}</small></div></div><button className="secondary-button" onClick={() => void onSignOut()}><LogOut size={15}/> Sign out</button></section></div></>}
    </div><footer className="footer"><span>© 2025 Universal AI Factory</span><span><i className={api ? 'footer-online' : ''}/> {api ? 'API connected' : apiError ? 'API offline' : 'Checking API'}</span><button onClick={() => setNotice('Documentation is available in the repository README and docs folder.')}>Documentation ↗</button></footer></main>
  </div>
}

function projectLabel(type: Project['project_type']) { return type === 'model' ? 'AI Model' : type === 'agent' ? 'Agent' : 'AI Application' }
function projectColor(type: Project['project_type']) { return type === 'model' ? 'violet' : type === 'agent' ? 'mint' : 'blue' }
function Stat({ icon: Icon, tone, label, value, foot }: { icon: typeof LayoutDashboard; tone: string; label: string; value: string; foot: string }) { return <article className="stat-card"><div className={`stat-icon ${tone}`}><Icon size={18}/></div><span className="stat-label">{label}</span><strong className="stat-value">{value}</strong><span className="stat-foot">{foot}</span></article> }
function ProjectRow({ project, onClick }: { project: Project; onClick: () => void }) { return <button className="project-row" onClick={onClick}><div className={`row-icon ${projectColor(project.project_type)}`}><Layers3 size={18}/></div><span className="project-info"><strong>{project.name}</strong><small>{project.description || projectLabel(project.project_type)}</small></span><span className="kind-badge">{projectLabel(project.project_type)}</span><span className="status-pill ready"><i/> Saved</span><span className="row-date">{new Date(project.updated_at).toLocaleDateString()}</span><span className="row-arrow">→</span></button> }
function QuickAction({ icon: Icon, color, title, note, onClick }: { icon: typeof LayoutDashboard; color: string; title: string; note: string; onClick: () => void }) { return <button className="quick-action" onClick={onClick}><span className={`quick-icon ${color}`}><Icon size={17}/></span><span><strong>{title}</strong><small>{note}</small></span><span className="quick-arrow">↗</span></button> }
function ToolPage({ page, setNotice }: { page: keyof typeof pageCopy; setNotice: (message: string) => void }) { const info = pageCopy[page]; const Icon = info.icon; const [values, setValues] = useState<string[]>(info.fields.map(() => '')); return <><div className="welcome-row"><div><div className="eyebrow">FACTORY TOOLS</div><h1>{page}</h1><p>{info.subtitle}</p></div><span className="tool-status"><span className="live-dot muted"/> Integration pending</span></div><div className="tool-layout"><section className="panel tool-form-panel"><div className="panel-heading"><div><h2><Icon size={19}/> Set up your workspace</h2><p>Review integration status before you start.</p></div></div><form onSubmit={event => { event.preventDefault(); setNotice(`${page} does not call an AI provider yet. Your information was not sent or used to generate output.`) }}>{info.fields.map((field, index) => <label className="form-field" key={field}>{field}{field.toLowerCase().includes('provider') || field.toLowerCase().includes('framework') ? <select value={values[index]} onChange={event => setValues(values.map((value, i) => i === index ? event.target.value : value))}><option value="">Choose when integration is available</option><option value="undecided">Not selected</option></select> : field.toLowerCase().includes('purpose') || field.toLowerCase().includes('objective') || field.toLowerCase().includes('question') || field.toLowerCase().includes('tools') ? <textarea rows={4} placeholder={`Describe ${field.toLowerCase()}...`} value={values[index]} onChange={event => setValues(values.map((value, i) => i === index ? event.target.value : value))}/> : <input placeholder={`Enter ${field.toLowerCase()}...`} value={values[index]} onChange={event => setValues(values.map((value, i) => i === index ? event.target.value : value))}/>}</label>)}<div className="form-actions"><button type="submit" className="primary-button"><Sparkles size={16}/> Check setup</button><button type="button" className="secondary-button" onClick={() => { setValues(info.fields.map(() => '')); setNotice('Draft fields cleared.') }}>Clear draft</button></div></form></section><aside className="panel integration-card"><div className="integration-orb"><Icon size={22}/></div><div className="eyebrow">INTEGRATION STATUS</div><h2>Provider connection needed</h2><p>This workspace does not have an AI provider connected. No models, analysis, training, or generated applications will be fabricated.</p><div className="integration-divider"/><div className="integration-check"><span className="status-pill pending"><i/> Not implemented</span><span>Provider connection</span></div><div className="integration-check"><span className="status-pill pending"><i/> Not implemented</span><span>Secure job execution</span></div><button className="text-button" onClick={() => setNotice('Provider setup is a follow-up integration. See docs/architecture.md.')}>View integration roadmap →</button></aside></div></> }
