import { lazy, Suspense, useEffect, useState } from 'react'
import { Activity, Aperture, BookOpen, CircleHelp, Database, FileText, History, House, Menu, Moon, PenLine, Settings, Sun, X, Layers3, type LucideIcon } from 'lucide-react'
import { message, modes, pct, request, type Entry, type Health, type Mode } from './api'
import Character from './Character'
import ImageLab from './ImageLab'
import DocumentStudio from './Document'
import Batch from './Batch'
import { HistoryPageView, HistoryTable } from './History'
import { Busy, Heading, ModeSelect, Notice } from './ui'

const ModelIntelligence = lazy(() => import('./Research').then(module => ({ default: module.ModelIntelligence })))
const DatasetWorkshop = lazy(() => import('./Research').then(module => ({ default: module.DatasetWorkshop })))

type Theme = 'system' | 'light' | 'dark'
type Preferences = { theme: Theme; mode: Mode; live: boolean }
const defaults: Preferences = { theme: 'light', mode: 'all', live: false }
const sections: { key: string; title: string; icon: LucideIcon; main?: boolean; description?: string }[] = [
  { key: 'overview', title: 'Home', icon: House, main: true },
  { key: 'character', title: 'Write', icon: PenLine, main: true, description: 'Draw a character and review its closest matches.' },
  { key: 'image', title: 'Scan', icon: Aperture, main: true, description: 'See how a character image becomes a prediction.' },
  { key: 'document', title: 'Transcribe', icon: FileText, main: true, description: 'Turn handwritten lines into editable text.' },
  { key: 'batch', title: 'Batch', icon: Layers3, main: true, description: 'Review a queue of character images at once.' },
  { key: 'models', title: 'Intelligence', icon: Activity, main: true },
  { key: 'datasets', title: 'Dataset Workshop', icon: Database },
  { key: 'history', title: 'Library', icon: History, main: true },
  { key: 'settings', title: 'Settings', icon: Settings, main: true },
  { key: 'about', title: 'About', icon: CircleHelp },
]

function getPreferences(): Preferences {
  try {
    const preference = JSON.parse(localStorage.getItem('inksense-preferences') || '{}')
    return { theme: ['light', 'dark', 'system'].includes(preference.theme) ? preference.theme : defaults.theme,
      mode: Object.hasOwn(modes, preference.mode || '') ? preference.mode : defaults.mode,
      live: preference.live === true }
  } catch { return defaults }
}
function useRoute() {
  const read = () => window.location.hash.replace(/^#\/?/, '').split('/')
  const [route, setRoute] = useState(read)
  useEffect(() => {
    const change = () => { setRoute(read()); window.scrollTo(0, 0) }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])
  return route
}

function Overview({ health }: { health: Health | null | undefined }) {
  const [metrics, setMetrics] = useState<{ mnist?: { accuracy: number }; emnist_v3?: { accuracy: number }; emnist_v5?: { accuracy: number; top5: number } } | null>(null)
  const [history, setHistory] = useState<Entry[] | null>(null)
  const [errors, setErrors] = useState<Record<string, string>>({})
  useEffect(() => {
    let current = true
    const failed = (key: string) => (failure: unknown) => { if (current) setErrors(previous => ({ ...previous, [key]: message(failure) })) }
    void request<NonNullable<typeof metrics>>('/api/metrics').then(next => { if (current) setMetrics(next) }).catch(failed('metrics'))
    void request<{ items: Entry[] }>('/api/history?limit=5').then(next => { if (current) setHistory(next.items) }).catch(failed('history'))
    return () => { current = false }
  }, [])
  return <>
    <header className="notebook-cover">
      <div className="cover-copy"><span className="eyebrow">Handwriting notebook</span><h1>InkSense<span>Studio Edition</span></h1>
        <p>Write a character, scan an image, or turn a handwritten page into editable text.</p>
        <div className="actions"><a className="button primary" href="#/character"><PenLine size={18} /> Open a writing sheet</a><a className="button" href="#/image"><Aperture size={18} /> Scan an image</a></div>
      </div>
      <div className="cover-specimen" aria-hidden="true"><div className="cover-paper"><i>Aa</i><i>Bb</i><i>Cc</i></div></div>
    </header>
    <section className="index-row" aria-label="Notebook workspaces">
      <h2>Open a workspace</h2>
      <div className="workspace-index">{sections.filter(section => section.description).map(section => <a key={section.key} href={'#/' + section.key}><section.icon size={20} /><span><strong>{section.title}</strong><small>{section.description}</small></span></a>)}</div>
    </section>
    <div className="home-ledger">
      <section className="panel recent"><div className="section-title"><h2>Recent work</h2><a href="#/history">Open Library</a></div>
        {errors.history ? <Notice error>{errors.history}</Notice> : !history ? <Busy>Reading saved runs</Busy> : history.length ? <HistoryTable entries={history} /> : <div className="empty-state"><History size={23} /><h3>No saved recognitions</h3><p>Manual recognition is saved when history is enabled.</p></div>}
      </section>
      <section className="panel home-reference"><span className="eyebrow">Model notes</span><h2>Independent tests</h2>
        {errors.metrics ? <Notice error>{errors.metrics}</Notice> : <dl className="availability"><div><dt>MNIST V1 · digits</dt><dd>{metrics?.mnist ? pct(metrics.mnist.accuracy) : '—'}</dd></div><div><dt>EMNIST V3 · characters</dt><dd>{metrics?.emnist_v3 ? pct(metrics.emnist_v3.accuracy) : '—'}</dd></div>{metrics?.emnist_v5 && <div><dt>EMNIST V5 · characters</dt><dd>{pct(metrics.emnist_v5.accuracy)}</dd></div>}<div><dt>TrOCR · handwritten lines</dt><dd>{health?.ocr === 'loaded' ? 'Loaded' : health ? 'Loads on first use' : '—'}</dd></div></dl>}
        <p className="muted">Dataset scores measure performance on their own test splits.</p><a href="#/models">Open Intelligence</a>
      </section>
    </div>
  </>
}

function SettingsView({ prefs, change, health }: { prefs: Preferences; change: (value: Preferences) => void; health: Health | null | undefined }) {
  const [retention, setRetention] = useState<number | null>(null)
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  useEffect(() => {
    let current = true
    void request<{ retention: number }>('/api/settings/history').then(next => { if (current) setRetention(next.retention) })
      .catch(failure => { if (current) setError(message(failure)) })
    return () => { current = false }
  }, [])
  async function update(days: number) {
    setSaving(true); setStatus(''); setError('')
    try {
      const next = await request<{ retention: number }>('/api/settings/history', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ retention: days }) })
      setRetention(next.retention); setStatus('History preference saved.')
    } catch (failure) { setError(message(failure)) }
    finally { setSaving(false) }
  }
  return <><Heading eyebrow="Workspace" title="Settings">Manage appearance, recognition defaults, and local history.</Heading>
    <div className="two-up"><section className="panel preference"><h2>Appearance and recognition</h2>
      <label className="field">Theme<select value={prefs.theme} onChange={e => change({ ...prefs, theme: e.target.value as Theme })}><option value="system">Follow system</option><option value="light">Light</option><option value="dark">Dark</option></select></label>
      <ModeSelect value={prefs.mode} change={mode => change({ ...prefs, mode })} />
      <label className="check"><input type="checkbox" checked={prefs.live} onChange={e => change({ ...prefs, live: e.target.checked })} /> Enable live preview by default</label>
    </section><section className="panel preference"><h2>History retention</h2><p>History lives on this computer. Shorter retention immediately removes older entries. Turning off saving keeps existing entries available for review or deletion.</p>
      <label className="field">Retention<select disabled={retention === null || saving} value={retention ?? ''} onChange={e => { const days = Number(e.target.value); if (days <= 0 || window.confirm(`Delete records older than ${days} days and apply retention?`)) void update(days) }}>
        <option value="" disabled>Unavailable</option><option value="-1">Keep indefinitely</option><option value="0">Pause new history</option><option value="7">7 days</option><option value="30">30 days</option><option value="90">90 days</option></select></label>
      {error && <Notice error>{error}</Notice>}{status && <Notice>{status}</Notice>}
    </section></div>
    <section className="panel"><h2>System and models</h2><p>Inference device {health?.device.toUpperCase() || 'unavailable'} · Local API {health ? 'online' : health === null ? 'offline' : 'checking'}</p><a href="#/about">About the project and attribution</a></section>
  </>
}

function About() {
  return <><Heading eyebrow="CodeAlpha · Machine Learning Internship" title="About InkSense">Studio Edition brings handwriting recognition and experiment analysis into one local application.</Heading>
    <div className="two-up"><section className="panel"><BookOpen size={23} /><h2>CodeAlpha Task 3</h2><p>The project demonstrates handwritten character recognition, computer vision preprocessing, explainable CNN predictions, and multi-line transcription. The project author independently trained the MNIST and EMNIST classifiers.</p><p>Microsoft’s TrOCR Small Handwritten is a pretrained handwritten-line model. InkSense uses it for transcription on the CPU.</p></section>
    <section className="panel"><h2>Recognition limitations</h2><p>The CNN expects one isolated glyph. Similar handwritten characters can receive close scores. The review flags use heuristic thresholds.</p><p>Document segmentation expects upright, clean, single-column handwriting. Overlapping, skewed, ruled, and multi-column pages may require manual correction. Transcripts always benefit from review.</p></section></div>
    <section className="panel"><h2>Credits and data</h2><p>MNIST by Yann LeCun, Corinna Cortes, and Christopher Burges. EMNIST by Gregory Cohen, Saeed Afshar, Jonathan Tapson, and André van Schaik, distributed by NIST. TrOCR by Microsoft Research.</p><div className="actions"><a className="button" href="https://huggingface.co/datasets/ylecun/mnist" target="_blank" rel="noreferrer">MNIST</a><a className="button" href="https://www.nist.gov/itl/products-and-services/emnist-dataset" target="_blank" rel="noreferrer">NIST EMNIST</a><a className="button" href="https://huggingface.co/microsoft/trocr-small-handwritten" target="_blank" rel="noreferrer">TrOCR</a></div></section>
  </>
}

export default function App() {
  const [route, entryId] = useRoute()
  const active = sections.find(section => section.key === route)?.key || 'overview'
  const [prefs, setPrefs] = useState(getPreferences)
  const [mobile, setMobile] = useState(false)
  const [dark, setDark] = useState(false)
  const [health, setHealth] = useState<Health | null>()
  useEffect(() => {
    localStorage.setItem('inksense-preferences', JSON.stringify(prefs))
    const media = window.matchMedia('(prefers-color-scheme: dark)')
    function apply() { const value = prefs.theme === 'system' ? media.matches : prefs.theme === 'dark'; setDark(value); document.documentElement.dataset.theme = value ? 'dark' : 'light' }
    apply()
    media.addEventListener('change', apply)
    return () => media.removeEventListener('change', apply)
  }, [prefs])
  useEffect(() => {
    let current = true
    const check = () => { void request<Health>('/api/health').then(next => { if (current) setHealth(next) }).catch(() => { if (current) setHealth(null) }) }
    check()
    const interval = window.setInterval(check, 10000)
    return () => { current = false; window.clearInterval(interval) }
  }, [active])
  const pages = {
    overview: <Overview health={health} />, character: <Character defaultMode={prefs.mode} defaultLive={prefs.live} health={health} />,
    image: <ImageLab defaultMode={prefs.mode} />, document: <DocumentStudio />, batch: <Batch defaultMode={prefs.mode} />,
    models: <ModelIntelligence />, datasets: <DatasetWorkshop />, history: <HistoryPageView key={entryId || 'list'} entryId={entryId} />,
    settings: <SettingsView prefs={prefs} change={setPrefs} health={health} />, about: <About />,
  }
  return <div className="shell">
    <a className="skip" href="#main" onClick={e => { e.preventDefault(); document.getElementById('main')?.focus() }}>Skip to content</a>
    <header className="studio-shell">
      <div className="studio-masthead">
        <a className="brand" href="#/overview" onClick={() => setMobile(false)}><img src="/favicon.svg" alt="" width="43" height="43" /><span><strong>InkSense</strong><small>STUDIO EDITION</small></span></a>
        <div className="top-actions"><span className={`health ${health ? 'online' : ''}`}><i />{health ? 'Local API online' : health === null ? 'Local API offline' : 'Checking API'}</span>
          <button className="theme-toggle" title="Toggle theme" aria-label={dark ? 'Use light theme' : 'Use dark theme'} onClick={() => setPrefs({ ...prefs, theme: dark ? 'light' : 'dark' })}>{dark ? <Sun size={18} /> : <Moon size={18} />}</button>
          <button className="menu-toggle" aria-expanded={mobile} aria-controls="site-nav" aria-label={mobile ? 'Close navigation' : 'Open navigation'} onClick={() => setMobile(!mobile)}>{mobile ? <X size={21} /> : <Menu size={21} />}</button>
        </div>
      </div>
      <nav className={`notebook-nav ${mobile ? 'menu-open' : ''}`} id="site-nav" aria-label="Main navigation">
        {sections.filter(section => section.main).map(section => <a key={section.key} href={'#/' + section.key}
          aria-current={active === section.key || (active === 'datasets' && section.key === 'models') || (active === 'about' && section.key === 'settings') ? 'page' : undefined}
          onClick={() => setMobile(false)}><section.icon size={17} />{section.title}</a>)}
      </nav>
    </header>
    <main id="main" tabIndex={-1} className={`page-${active}`} key={active}><Suspense fallback={<Busy>Opening workspace</Busy>}>{pages[active as keyof typeof pages]}</Suspense></main>
  </div>
}
