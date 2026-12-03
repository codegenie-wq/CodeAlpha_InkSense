import { useState } from 'react'
import { Clipboard, Download, ScanLine, Trash2 } from 'lucide-react'
import { API, download, message, ms, upload, type Box, type DocumentPreview, type Transcript } from './api'
import { Busy, Heading, Notice, UploadZone } from './ui'
import { useObjectUrl } from './hooks'

type Regions = DocumentPreview & { boxes: Box[]; dimensions: [number, number]; preview?: string }

export default function DocumentStudio() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<'original' | 'cleaned'>('original')
  const [layout, setLayout] = useState<'line' | 'page'>('line')
  const [regions, setRegions] = useState<Regions | null>(null)
  const [imageSize, setImageSize] = useState<[number, number] | null>(null)
  const [result, setResult] = useState<Transcript | null>(null)
  const [text, setText] = useState('')
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [feedback, setFeedback] = useState('')
  const original = useObjectUrl(file)
  const cleaned = regions?.cleaned_preview || result?.cleaned_preview
  const cleanup = regions?.cleanup || result?.cleanup
  const aligned = preview === 'cleaned' || !regions?.cleanup?.rotation_degrees
  const words = text.trim().split(/\s+/u).filter(Boolean).length

  function choose(next: File) {
    setFile(next); setPreview('original'); setImageSize(null); setRegions(null); setResult(null); setText(''); setError(''); setFeedback('')
  }
  async function detect() {
    if (!file) return
    setBusy('Finding lines'); setError('')
    try {
      setRegions(await upload<Regions>('/api/text/segments', file))
      setPreview('cleaned')
    }
    catch (failure) { setError(message(failure)) }
    finally { setBusy('') }
  }
  function addRegion() {
    const dimensions = regions?.dimensions || imageSize
    if (!dimensions) return
    const boxes = regions?.boxes || []
    const top = Math.min(dimensions[1] - 1, boxes.at(-1)?.[3] ?? 0)
    setRegions({ ...regions, dimensions, boxes: [...boxes, [0, top, dimensions[0], Math.min(dimensions[1], top + Math.max(1, Math.round(dimensions[1] / 8)))]] })
  }
  function changeRegion(index: number, edge: number, value: string) {
    if (!regions || !Number.isFinite(Number(value))) return
    const boxes = regions.boxes.map((box, row) => row === index ? box.map((item, column) => column === edge ? Number(value) : item) as Box : box)
    setRegions({ ...regions, boxes })
  }
  async function recognize() {
    if (!file) return
    setBusy('Transcribing on CPU'); setError(''); setFeedback('')
    try {
      const options: Record<string, string | boolean> = { layout, save: true }
      if (layout === 'page' && regions?.boxes.length) {
        options.regions = JSON.stringify(regions.boxes)
        options.region_space = regions.cleaned_preview ? 'cleaned' : 'original'
      }
      const next = await upload<Transcript>('/api/text', file, options)
      if (layout === 'page') setRegions(next)
      setPreview('cleaned')
      setResult(next)
      setText(next.text)
    } catch (failure) { setError(message(failure)) }
    finally { setBusy('') }
  }
  async function exportPdf() {
    setBusy('Generating PDF'); setError('')
    try {
      const response = await fetch(API + '/api/exports/pdf', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) })
      if (!response.ok) throw new Error('PDF generation failed. Verify the backend is running and the transcript is under 100,000 characters.')
      download('inksense-transcript.pdf', await response.blob())
    } catch (failure) { setError(message(failure)) }
    finally { setBusy('') }
  }
  return <>
    <Heading eyebrow="Recognition workspace" title="Transcribe">Transcribe handwritten lines locally with Microsoft’s pretrained TrOCR Small Handwritten.</Heading>
    <div className="workbench transcript-layout">
      <section className="panel">
        <h2>Handwritten input</h2>
        <UploadZone onFiles={files => choose(files[0])} disabled={!!busy} label={file ? 'Replace handwriting image' : 'Choose a handwriting image'} />
        {file && <><p className="filename">{file.name}</p><figure className="image-well document-preview"><div className="bounded">
          <img src={(preview === 'cleaned' && cleaned) || original || undefined} alt={preview === 'cleaned' && cleaned ? 'Cleaned document preview' : 'Original document preview'} onLoad={event => { if (preview === "original") setImageSize([event.currentTarget.naturalWidth, event.currentTarget.naturalHeight]) }} onError={() => setError('The document cannot be previewed. Try PNG or JPEG.')} />
          {layout === 'page' && aligned && regions?.boxes.map(([left, top, right, bottom], index) => <span className="outline numbered" key={index} style={{ left: left / regions.dimensions[0] * 100 + '%', top: top / regions.dimensions[1] * 100 + '%', width: (right - left) / regions.dimensions[0] * 100 + '%', height: (bottom - top) / regions.dimensions[1] * 100 + '%' }}><b>{index + 1}</b></span>)}
        </div></figure>
          {cleaned && <div className="tools" aria-label="Document preview">
            <button type="button" aria-pressed={preview === 'original'} onClick={() => setPreview('original')}>Original</button>
            <button type="button" aria-pressed={preview === 'cleaned'} onClick={() => setPreview('cleaned')}>Cleaned</button>
          </div>}
          {preview === 'cleaned' && cleanup && <p className="muted">
            {cleanup.frame.some(Boolean) && 'Paper border removed. '}
            {cleanup.ruling_lines > 0 && (cleanup.ruling_lines + ' paper rules reduced. ')}
            {cleanup.rotation_degrees !== 0 && 'Page straightened. '}
            Contrast normalized.
          </p>}
        </>}
        <label className="field">Document layout<select value={layout} disabled={!!busy} onChange={e => { setLayout(e.target.value as 'line' | 'page'); setRegions(null); setPreview('original'); setError('') }}><option value="line">Single handwritten line</option><option value="page">Multi-line page</option></select></label>
        {layout === 'page' && <><p className="muted">Use a single-column page with clearly spaced lines. Inspect detected regions on the cleaned preview before transcribing.</p>
          <div className="tools"><button disabled={!file || !!busy} onClick={() => void detect()}>Detect lines</button><button disabled={!imageSize || !!busy || (regions?.boxes.length ?? 0) >= 24} onClick={addRegion}>Add region</button></div>
          {!!regions?.boxes.length && <details open><summary>Edit line regions in pixels</summary>
            {regions.boxes.map((box, index) => <fieldset className="line-edit" key={index}><legend>Line {index + 1}</legend>
              {['Left', 'Top', 'Right', 'Bottom'].map((side, edge) => <label className="field" key={side}>{side}<input type="number" min="0" max={regions.dimensions[edge % 2]} value={box[edge]} disabled={!!busy} onChange={e => changeRegion(index, edge, e.target.value)} /></label>)}
              <button aria-label={`Remove line ${index + 1}`} disabled={!!busy} onClick={() => setRegions({ ...regions, boxes: regions.boxes.filter((_, row) => row !== index) })}><Trash2 size={16} /></button>
            </fieldset>)}
          </details>}</>}
        <div className="actions"><button className="primary" disabled={!file || !!busy} onClick={() => void recognize()}><ScanLine size={17} /> Transcribe & save</button>{busy && <Busy>{busy}</Busy>}</div>
        {error && <Notice error>{error}</Notice>}
        <p className="muted">First use loads the model and may require a download. Review the transcript for recognition errors.</p>
      </section>
      <section className="panel">
        <div className="section-title"><h2>Transcript</h2><span className="muted">{words} words · {Array.from(text).length} characters</span></div>
        <textarea className="transcript" aria-label="Editable transcript" value={text} onChange={e => setText(e.target.value)} placeholder="Your editable transcription appears here." />
        {result?.auto_page && <p className="muted">Multiple lines detected and transcribed in reading order.</p>}
        {result && <p className="muted">{result.model} · {ms(result.latency_ms)} · {result.lines.length} {result.lines.length === 1 ? 'line' : 'lines'}</p>}
        <div className="actions">
          <button disabled={!text.trim()} onClick={() => { void navigator.clipboard.writeText(text).then(() => setFeedback('Transcript copied.')).catch(() => setError('Clipboard access is unavailable. Use the TXT download.')) }}><Clipboard size={17} /> Copy</button>
          <button disabled={!text.trim()} onClick={() => download('inksense-transcript.txt', new Blob([text], { type: 'text/plain;charset=utf-8' }))}><Download size={17} /> TXT</button>
          <button disabled={!text.trim() || !!busy} onClick={() => void exportPdf()}><Download size={17} /> PDF</button>
        </div>
        {feedback && <Notice>{feedback}</Notice>}
      </section>
    </div>
  </>
}

