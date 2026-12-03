import { useEffect, useState } from 'react'
import { Crop, RotateCw, ScanLine } from 'lucide-react'
import { message, upload, type Box, type Mode, type Prediction } from './api'
import { Busy, Heading, ModeSelect, Notice, PredictionCard, UploadZone } from './ui'
import { useObjectUrl } from './hooks'
import SampleForm from './SampleForm'

type ScanCleanup = 'auto' | 'frame' | 'off'

const fullCrop: Box = [0, 0, 100, 100]
const cropLabels = ['Left edge', 'Top edge', 'Right edge', 'Bottom edge']

async function editedImage(file: File, url: string, turn: number, crop: Box) {
  if (!turn && crop.every((value, index) => value === fullCrop[index])) return file
  const source = new Image()
  source.src = url
  await source.decode()
  if (source.width * source.height > 16_000_000 || Math.max(source.width, source.height) > 8192) throw new Error('Use an image below 16 megapixels and 8192 pixels per side.')
  const rotated = document.createElement('canvas')
  rotated.width = turn % 2 ? source.height : source.width
  rotated.height = turn % 2 ? source.width : source.height
  const context = rotated.getContext('2d')!
  context.translate(rotated.width / 2, rotated.height / 2)
  context.rotate(turn * Math.PI / 2)
  context.drawImage(source, -source.width / 2, -source.height / 2)
  const [left, top, right, bottom] = crop.map((value, index) => Math.round(value * (index % 2 ? rotated.height : rotated.width) / 100))
  const canvas = document.createElement('canvas')
  canvas.width = right - left
  canvas.height = bottom - top
  if (Math.min(canvas.width, canvas.height) < 3) throw new Error('Choose a larger crop.')
  canvas.getContext('2d')!.drawImage(rotated, left, top, canvas.width, canvas.height, 0, 0, canvas.width, canvas.height)
  const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/png'))
  if (!blob) throw new Error('The edited image could not be encoded.')
  return new File([blob], file.name.replace(/\.[^.]+$/, '') + '.png', { type: 'image/png' })
}

export function Diagnostics({ result, original }: { result: Prediction; original?: string }) {
  const [stage, setStage] = useState('normalized')
  const [zoom, setZoom] = useState(1)
  const source = original || result.preprocessing?.grayscale
  const cleanup = result.scan_cleanup
  const box = result.bounding_box
  const dimensions = result.dimensions
  if (!result.preprocessing) return null
  const stages: Record<string, string> = { ...result.preprocessing, ...(result.heatmap && { heatmap: result.heatmap }), ...(result.overlay && { overlay: result.overlay }) }
  return <section className="panel diagnostics">
    <div className="section-title"><h2>Preprocessing pipeline</h2><label className="field compact">Zoom <input type="range" min="1" max="5" step=".25" value={zoom} onChange={e => setZoom(Number(e.target.value))} /></label></div>
    <div className="comparison">
      <figure><figcaption>{original ? 'Original Scan input' : 'Grayscale input'} · bounding box</figcaption><div className="image-well pan"><div className="bounded" style={{ scale: zoom }}>
        {source && <img src={source} alt="Recognition input" />}
        {box && dimensions && <span className="outline" aria-label="Detected handwriting bounding box" style={{ left: 100 * box[0] / dimensions[0] + '%', top: 100 * box[1] / dimensions[1] + '%', width: 100 * box[2] / dimensions[0] + '%', height: 100 * box[3] / dimensions[1] + '%' }} />}
      </div></div></figure>
      <figure><figcaption className="capitalize">{stage}</figcaption><div className="image-well pan"><img className="diagnostic-image" style={{ scale: zoom }} src={stages[stage]} alt={stage + ' preprocessing output'} /></div></figure>
    </div>
    <div className="tools" aria-label="Pipeline stages">{Object.entries(stages).map(([key, src]) => <button className="stage capitalize" key={key} aria-pressed={key === stage} onClick={() => { setStage(key); setZoom(1) }}><img src={src} alt="" />{key}</button>)}</div>
    {cleanup && stages.cleaned && <p className="muted">
      {cleanup.trim.some(Boolean) && 'Paper borders trimmed. '}
      {(cleanup.horizontal_lines > 0 || cleanup.vertical_lines > 0) &&
        `Rules removed · ${cleanup.horizontal_lines} horizontal · ${cleanup.vertical_lines} vertical. `}
      {result.stroke_adjustment && result.stroke_adjustment !== 'unchanged' && `Strokes ${result.stroke_adjustment}.`}
    </p>}
    {result.threshold !== undefined && <p className="muted">Otsu threshold {result.threshold.toFixed(0)} · Ink pixels {((result.foreground_ratio || 0) * 100).toFixed(1)}% · Grad-CAM is aligned to the normalized image.</p>}
  </section>
}

export default function ImageLab({ defaultMode }: { defaultMode: Mode }) {
  const [file, setFile] = useState<File | null>(null)
  const [label, setLabel] = useState('')
  const [sent, setSent] = useState<File | null>(null)
  const [turn, setTurn] = useState(0)
  const [crop, setCrop] = useState<Box>(fullCrop)
  const [cropOpen, setCropOpen] = useState(false)
  const [mode, setMode] = useState(defaultMode)
  const [cleanup, setCleanup] = useState<ScanCleanup>('auto')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<Prediction | null>(null)
  const url = useObjectUrl(file)
  const sentUrl = useObjectUrl(sent)
  const [prepared, setPrepared] = useState('')
  function reset() { setLabel(''); setError(''); setResult(null); setSent(null) }
  function select(next: File) { reset(); setTurn(0); setCrop(fullCrop); setCropOpen(false); setFile(next) }
  useEffect(() => {
    const paste = (e: ClipboardEvent) => {
      const image = Array.from(e.clipboardData?.files ?? []).find(value => value.type.startsWith('image/'))
      if (image && !busy) { e.preventDefault(); select(image) }
    }
    window.addEventListener('paste', paste)
    return () => window.removeEventListener('paste', paste)
  }, [busy])
  useEffect(() => {
    let keep = true
    let preview = ''
    if (file && url && turn) void editedImage(file, url, turn, fullCrop)
      .then(image => { if (keep) { preview = URL.createObjectURL(image); setPrepared(preview) } })
      .catch(() => { if (keep) setPrepared('') })
    return () => { keep = false; if (preview) URL.revokeObjectURL(preview); setPrepared('') }
  }, [file, url, turn])

  async function analyze() {
    if (!file || !url) return
    setBusy(true)
    reset()
    try {
      if (file.size > 10 * 1024 * 1024) throw new Error('Use an upload of 10 MiB or less.')
      const image = await editedImage(file, url, turn, crop)
      setResult(await upload<Prediction>('/api/predict', image, { mode, kind: 'image', save: true, scan_cleanup: cleanup }))
      setSent(image)
    } catch (failure) { setError(message(failure)) }
    finally { setBusy(false) }
  }
  function changeCrop(index: number, raw: number) {
    const next = [...crop] as Box
    next[index] = index < 2 ? Math.min(raw, crop[index + 2] - 1) : Math.max(raw, crop[index - 2] + 1)
    setCrop(next)
    reset()
  }
  return <>
    <Heading eyebrow="Recognition workspace" title="Scan">Upload or paste a character to examine every stage between the source image and the prediction.</Heading>
    <div className="workbench scan-layout">
      <section className="panel">
        <h2>Source image</h2>
        <UploadZone onFiles={files => select(files[0])} disabled={busy} label={file ? 'Replace image' : 'Choose an image'} />
        {!file && <p className="muted">You can also paste an image from your clipboard.</p>}
        {file && <><p className="filename">{file.name}</p><figure className="image-well">
          <div className="bounded"><img src={(turn ? prepared : url) || url || undefined} alt="Image selected for analysis" onError={() => setError('This image cannot be previewed. Try PNG or JPEG.')} />
          {cropOpen && <span className="outline" style={{ left: crop[0] + '%', top: crop[1] + '%', width: crop[2] - crop[0] + '%', height: crop[3] - crop[1] + '%' }} />}</div>
        </figure><div className="tools"><button disabled={busy} onClick={() => { setTurn((turn + 1) % 4); setCrop(fullCrop); reset() }}><RotateCw size={17} /> Rotate 90°</button><button disabled={busy} aria-expanded={cropOpen} onClick={() => setCropOpen(!cropOpen)}><Crop size={17} /> Crop</button></div></>}
        {file && cropOpen && <fieldset className="crop-controls"><legend>Crop edges as percentages of the rotated image</legend>{cropLabels.map((label, index) => <label className="field" key={label}>{label}<input type="range" min="0" max="100" value={crop[index]} disabled={busy} onChange={e => changeCrop(index, Number(e.target.value))} /><output>{crop[index]}%</output></label>)}<button disabled={busy} onClick={() => { setCrop(fullCrop); reset() }}>Reset crop</button></fieldset>}
        <label className="field compact">Scan cleanup
          <select value={cleanup} disabled={busy} onChange={e => { setCleanup(e.target.value as ScanCleanup); reset() }}>
            <option value="auto">Automatic (borders and lines)</option>
            <option value="frame">Remove borders only</option>
            <option value="off">Off (original preprocessing)</option>
          </select>
        </label>
        <div className="actions"><ModeSelect value={mode} change={next => { setMode(next); reset() }} disabled={busy} /><button className="primary" disabled={!file || busy} onClick={() => void analyze()}>{busy ? <Busy>Analyzing</Busy> : <><ScanLine size={17} /> Analyze image</>}</button></div>
        {error && <Notice error>{error}</Notice>}
      </section>
      <div><PredictionCard result={result} onCandidate={setLabel} selected={label} />{sent && <SampleForm label={label} setLabel={setLabel} getFile={async () => sent} disabled={busy} />}</div>
    </div>
    {result && <Diagnostics result={result} original={sentUrl} />}
  </>
}

