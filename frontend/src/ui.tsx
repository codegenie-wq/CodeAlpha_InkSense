import { useState, type ReactNode } from 'react'
import { AlertCircle, Download, LoaderCircle, Upload } from 'lucide-react'
import { jsonDownload, modes, ms, pct, type Mode, type Prediction } from './api'

const accept = "image/png,image/jpeg,image/webp,image/bmp,.bmp"

export function Heading({ eyebrow, title, children }: { eyebrow: string; title: string; children: ReactNode }) {
  return <header className="page-heading"><span className="eyebrow">{eyebrow}</span><h1>{title}</h1><p>{children}</p></header>
}
export function Notice({ error, children }: { error?: boolean; children: ReactNode }) {
  return <div className={error ? 'notice error' : 'notice'} role={error ? 'alert' : 'status'}>{error && <AlertCircle size={17} />}{children}</div>
}
export function Busy({ children }: { children: ReactNode }) {
  return <span className="busy" role="status"><LoaderCircle size={16} className="spin" /> {children}</span>
}
export function ModeSelect({ value, change, disabled }: { value: Mode; change: (value: Mode) => void; disabled?: boolean }) {
  return <label className="field">Recognition mode<select value={value} disabled={disabled} onChange={e => change(e.target.value as Mode)}>{Object.entries(modes).map(([key, label]) => <option key={key} value={key}>{label}</option>)}</select></label>
}
export function UploadZone({ onFiles, multiple = false, disabled = false, label = 'Choose an image' }: { onFiles: (files: File[]) => void; multiple?: boolean; disabled?: boolean; label?: string }) {
  const [drag, setDrag] = useState(false)
  return <label className={`upload ${drag ? 'drag' : ''}`} onDragOver={e => { e.preventDefault(); if (!disabled) setDrag(true) }} onDragLeave={() => setDrag(false)} onDrop={e => { e.preventDefault(); setDrag(false); if (!disabled && e.dataTransfer.files.length) onFiles(Array.from(e.dataTransfer.files)) }}>
    <input type="file" accept={accept} multiple={multiple} disabled={disabled} aria-label={label} onChange={e => { if (e.target.files?.length) onFiles(Array.from(e.target.files)); e.target.value = '' }} />
    <Upload size={20} /><strong>{label}</strong><small>Drag and drop · PNG, JPEG, WebP, BMP</small>
  </label>
}
export function PredictionCard({ result, title = 'Recognition result', onCandidate, selected }: {
  result: Prediction | null; title?: string; onCandidate?: (value: string) => void; selected?: string
}) {
  if (!result) return <section className="prediction empty-result" aria-label={title}><span className="eyebrow">Reading</span><h2>{title}</h2><span className="empty-glyph" aria-hidden="true">Aa</span><p>Draw or upload a character to see its candidates and model input.</p></section>
  const normalized = result.normalized_input || result.preprocessing?.normalized
  const status = result.status === 'confident' ? 'Clear lead' : result.status === 'review' ? 'Review suggested' : 'Uncertain'
  return <section className="prediction result-reading" aria-label={title}>
    <div className="section-title"><h2>{title}</h2><span className={`status-pill ${result.status}`}>{status}</span></div>
    <div className="reading-specimen"><div><span className="eyebrow">Read as</span><span className="predicted-glyph">{result.prediction}</span></div>
      {normalized && <figure><img src={normalized} alt="Exact normalized model input" /><figcaption>Model input · 28 × 28</figcaption></figure>}</div>
    <div className="confidence-row"><span>Model confidence</span><strong>{pct(result.confidence)}</strong><meter min={0} max={1} value={result.confidence} aria-label="Model confidence" /></div>
    {result.foreground_touches_edge && <Notice>Ink touches the image edge. Redraw or recrop with space around the character to reduce clipping.</Notice>}
    <h3>Candidate comparison</h3>
    <div className="candidates">{result.alternatives.map(item => onCandidate ?
      <button key={item.character} type="button" aria-label={`Use ${item.character} as the correct character`} aria-pressed={selected === item.character} onClick={() => onCandidate(item.character)}>
        <b>{item.character}</b><meter min={0} max={1} value={item.confidence} aria-label={item.character + ' score'} /><span>{pct(item.confidence)}</span></button> :
      <div key={item.character}><b>{item.character}</b><meter min={0} max={1} value={item.confidence} aria-label={item.character + ' score'} /><span>{pct(item.confidence)}</span></div>)}</div>
    <dl className="metadata"><div><dt>Model</dt><dd>{result.model}</dd></div><div><dt>Prediction time</dt><dd>{ms(result.latency_ms)}</dd></div><div><dt>Candidate gap</dt><dd>{(result.margin * 100).toFixed(1)} points</dd></div>{result.input_profile && <div><dt>Input processing</dt><dd>{result.input_profile === 'baseline' ? 'Clean ink' : 'Adaptive background'}</dd></div>}</dl>
    <p className="muted">The review flag uses model score and the gap between the top two candidates. Similar shapes can remain ambiguous.</p>
    {result.heatmap && <details className="model-explain"><summary>Inspect Grad-CAM</summary><div className="explain"><div><h3>Activation overlay</h3><p className="muted">Regions that influenced the predicted class on the normalized character.</p></div><img src={result.overlay || result.heatmap} alt="Grad-CAM activation over the normalized character" /></div></details>}
    <div className="actions"><button onClick={() => jsonDownload('inksense-analysis.json', result)}><Download size={16} /> Export analysis</button>{result.history_id && <a className="button" href={`#/history/${result.history_id}`}>Open saved result</a>}</div>
  </section>
}
