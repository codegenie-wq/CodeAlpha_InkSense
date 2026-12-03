import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { API, message, pct, request } from './api'
import { Busy, Heading, Notice } from './ui'

type Metrics = Record<string, number | string | object>
type Model = { id: string; name: string; split: string; metrics: Metrics | null; parameters: number }
type Point = Record<string, number>
type Experiment = Model & {
  architecture: string[]; epochs: Point[]; classes: string[]; confusion: number[][] | null
  confused_pairs: { actual: string; predicted: string; count: number }[]
  class_report: { character: string; precision: number; recall: number; f1: number; support: number }[]
  application_comparison?: { id: string; samples: number; v4: number | null; v5: number | null }[]
  calibration: Point[]; images: Record<string, string>; configuration: Record<string, unknown>
}
type Dataset = { name: string; characters: string[]; samples: Record<string, string>; training: number; validation: number; test: number; distribution: { character: string; train_samples: number; test_samples: number }[] }

const sage = '#526b87'
const brass = '#bd7655'
const names: Record<string, string> = {
  train_accuracy: 'Training accuracy (%)', val_accuracy: 'Validation accuracy (%)',
  train_loss: 'Training loss', val_loss: 'Validation loss', val_macro_f1: 'Validation macro F1',
  mean_confidence: 'Mean confidence', accuracy: 'Observed accuracy', ideal: 'Perfect calibration',
}

function useData<T>(path: string): { data?: T; error?: string } {
  const [state, setState] = useState<{ path: string; data?: T; error?: string }>({ path: '' })
  useEffect(() => {
    let current = true
    void request<T>(path).then(data => { if (current) setState({ path, data }) })
      .catch(failure => { if (current) setState({ path, error: message(failure) }) })
    return () => { current = false }
  }, [path])
  return state.path === path ? state : {}
}
function Chart({ data, series, x = 'epoch', unit }: { data: Point[]; series: string[]; x?: string; unit?: string }) {
  const available = series.filter(key => data.some(row => row[key] !== undefined))
  if (!available.length) return <p className="muted">No saved values are available.</p>
  return <><div className="chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={data}>
    <CartesianGrid stroke="var(--line)" strokeDasharray="3 4" />
    <XAxis dataKey={x} stroke="var(--muted)" type={x === 'epoch' ? 'category' : 'number'} domain={x === 'epoch' ? undefined : [0, 1]} tickFormatter={x === 'epoch' ? undefined : value => pct(value)} />
    <YAxis stroke="var(--muted)" width={50} unit={unit} domain={x === 'epoch' ? ['auto', 'auto'] : [0, 1]} />
    <Tooltip /><Legend />
    {available.map((key, index) => <Line key={key} type="linear" dataKey={key} name={names[key] || key} stroke={[sage, brass, '#899090'][index]} dot={data.length < 12} strokeWidth={2} />)}
  </LineChart></ResponsiveContainer></div>
  {available.length < series.length && <p className="muted">Unavailable in the saved artifact: {series.filter(key => !available.includes(key)).map(key => names[key]).join(', ')}.</p>}</>
}
function metric(value: unknown, key: string) {
  if (typeof value !== 'number') return 'Unavailable'
  if (key === 'accuracy' || key.includes('accuracy') || key.includes('confidence')) return pct(value)
  if (key.endsWith('_ms')) return value.toFixed(3) + ' ms'
  if (key === 'model_size_mb') return value.toFixed(2) + ' MiB'
  return Number.isInteger(value) ? value.toLocaleString() : value.toFixed(6)
}
export function ModelIntelligence() {
  const [id, setId] = useState<string | null>(null)
  const [focusedClass, setFocusedClass] = useState('')
  const models = useData<{ classifiers: Model[] }>('/api/models')
  const active = id ?? (models.data?.classifiers.some(model => model.id === 'emnist_v5') ? 'emnist_v5' : 'emnist_v3')
  const detail = useData<Experiment>('/api/analytics/' + active)
  const experiment = detail.data
  const selected = experiment?.classes.indexOf(focusedClass) ?? -1
  return <>
    <Heading eyebrow="Model research" title="Intelligence">Inspect saved experiments, model behavior, and the evidence behind each release.</Heading>
    <div className="research-index"><a className="button" href="#/datasets">Dataset Workshop</a></div>
    <section className="panel"><h2>Model comparison</h2>
      {models.error ? <Notice error>{models.error}</Notice> : !models.data ? <Busy>Reading model metadata</Busy> : <div className="table-scroll"><table><thead><tr><th>Experiment</th><th>Evaluation split</th><th>Samples</th><th>Accuracy</th><th>Macro F1</th><th>Parameters</th></tr></thead>
        <tbody>{models.data.classifiers.map(model => <tr key={model.id}><th scope="row"><button aria-pressed={active === model.id} onClick={() => { setId(model.id); setFocusedClass('') }}>{model.name}</button></th><td>{model.split}</td><td>{metric(model.metrics?.samples ?? model.metrics?.test_samples, 'samples')}</td><td>{metric(model.metrics?.accuracy, 'accuracy')}</td><td>{metric(model.metrics?.macro_f1, 'macro_f1')}</td><td>{model.parameters.toLocaleString()}</td></tr>)}</tbody></table></div>}
      <p className="muted">The V2 validation split supported model selection. V1, V3, and V5 list independent test results when available.</p>
    </section>
    {detail.error && <Notice error>{detail.error}</Notice>}
    {!experiment && !detail.error && <Busy>Reading experiment artifacts</Busy>}
    {experiment && <>
      <section className="panel"><div className="section-title"><h2>{experiment.name}</h2><span className="status-pill">{experiment.split}</span></div>
        {experiment.metrics ? <dl className="metric-grid">{Object.entries(experiment.metrics).filter(([, value]) => typeof value === 'number').map(([key, value]) => <div key={key}><dt>{key.replaceAll('_', ' ')}</dt><dd>{metric(value, key)}</dd></div>)}</dl> : <Notice>Evaluation metrics are unavailable.</Notice>}
        {experiment.metrics?.category_metrics !== undefined && <div className="actions">{Object.entries(experiment.metrics.category_metrics as Record<string, { accuracy: number; samples: number }>).map(([key, value]) => <span key={key} className="status-pill capitalize">{key} {pct(value.accuracy)} · {value.samples.toLocaleString()} samples</span>)}</div>}
      </section>
      {experiment.application_comparison && <section className="panel"><h2>V4 and V5 application evaluation</h2>
        <div className="table-scroll"><table><thead><tr><th>Cohort</th><th>Samples</th><th>V4 accuracy</th><th>V5 accuracy</th></tr></thead><tbody>
          {experiment.application_comparison.map(row => <tr key={row.id}><th scope="row">{row.id.replaceAll('_', ' ')}</th><td>{row.samples.toLocaleString()}</td><td>{row.v4 == null ? 'Unavailable' : pct(row.v4)}</td><td>{row.v5 == null ? 'Unavailable' : pct(row.v5)}</td></tr>)}
        </tbody></table></div><p className="muted">The recovered reports are selected errors. The synthetic cohorts and dataset audit describe specific test conditions.</p></section>}
      <div className="two-up"><section className="panel"><h2>Accuracy by epoch</h2><Chart data={experiment.epochs} series={['train_accuracy', 'val_accuracy']} unit="%" /></section>
      <section className="panel"><h2>Loss by epoch</h2><Chart data={experiment.epochs} series={['train_loss', 'val_loss']} /></section>
      <section className="panel"><h2>Macro F1 progression</h2><Chart data={experiment.epochs} series={['val_macro_f1']} /></section>
      <section className="panel"><h2>Reliability diagram</h2>{experiment.calibration.length ? <Chart x="mean_confidence" data={[{ mean_confidence: 0, ideal: 0 }, ...experiment.calibration.map(row => ({ ...row, ideal: row.mean_confidence })), { mean_confidence: 1, ideal: 1 }]} series={['accuracy', 'ideal']} /> : <p className="muted">No saved calibration bins. Scalar calibration metrics appear above when available.</p>}</section></div>
      <div className="two-up"><section className="panel"><h2>Model architecture</h2><ol className="architecture">{experiment.architecture.map(layer => <li key={layer}>{layer}</li>)}</ol><p>{experiment.parameters.toLocaleString()} parameters calculated from the PyTorch architecture.</p></section>
      <section className="panel"><h2>Most common confusions</h2>{experiment.confused_pairs.length ? <div className="table-scroll"><table><thead><tr><th>Actual</th><th>Predicted</th><th>Count</th></tr></thead><tbody>{experiment.confused_pairs.map(pair => <tr key={pair.actual + pair.predicted}><td>{pair.actual}</td><td>{pair.predicted}</td><td>{pair.count.toLocaleString()}</td></tr>)}</tbody></table></div> : <p className="muted">Saved confusion counts unavailable.</p>}</section></div>
      <section className="panel"><div className="section-title"><h2>Confusion matrix</h2><label className="field">Actual class<select value={focusedClass} onChange={e => setFocusedClass(e.target.value)}><option value="">All classes</option>{experiment.classes.map(label => <option key={label}>{label}</option>)}</select></label></div>
        {experiment.confusion ? <div className="table-scroll matrix-scroll" tabIndex={0}><table className="matrix"><caption>Rows are actual labels. Columns are predicted labels. Color intensity is normalized within each row.</caption><thead><tr><th scope="col">Actual</th>{experiment.classes.map(label => <th scope="col" key={label}>{label}</th>)}</tr></thead>
          <tbody>{experiment.confusion.map((row, index) => selected >= 0 && selected !== index ? null : <tr key={index}><th scope="row">{experiment.classes[index]}</th>{row.map((count, column) => <td key={column} title={`${experiment.classes[index]} predicted as ${experiment.classes[column]}: ${count}`} style={{ backgroundColor: `rgba(82,107,135,${0.48 * count / Math.max(1, ...row)})` }}>{count}</td>)}</tr>)}</tbody>
        </table></div> : <p className="muted">No confusion matrix saved.</p>}
      </section>
      <section className="panel"><h2>Per-class metrics</h2>{experiment.class_report.length ? <div className="table-scroll matrix-scroll" tabIndex={0}><table><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead><tbody>{experiment.class_report.map(row => <tr key={row.character}><th scope="row">{row.character}</th><td>{row.precision.toFixed(4)}</td><td>{row.recall.toFixed(4)}</td><td>{row.f1.toFixed(4)}</td><td>{row.support.toLocaleString()}</td></tr>)}</tbody></table></div> : <p className="muted">No class report saved.</p>}</section>
      <section className="panel"><h2>Misclassified examples</h2>{experiment.images.misclassified ? <a href={API + experiment.images.misclassified} target="_blank" rel="noreferrer"><img className="artifact-image" loading="lazy" src={API + experiment.images.misclassified} alt={experiment.name + ' saved misclassified examples'} /></a> : <p className="muted">No gallery was saved for this experiment.</p>}</section>
      <section className="panel"><h2>Methodology and limitations</h2><p>MNIST V1 used a seeded train/validation split and selected its checkpoint on validation accuracy. EMNIST V2 used a stratified split. V3 reused the V2 split and initialized from V2, with inverse-square-root class weighting and validation macro F1 for checkpoint selection. V5 starts from V3 and uses bounded stroke and geometry augmentation and temperature calibration.</p><p>Confusions between visually similar glyphs and differences in writing style can drive errors. A model score and Grad-CAM map help triage results. They cannot verify the writer’s intent.</p><details><summary>Saved experiment configuration</summary><pre>{JSON.stringify(experiment.configuration, null, 2)}</pre></details></section>
    </>}
  </>
}

export function DatasetWorkshop() {
  const [id, setId] = useState('emnist')
  const dataset = useData<Dataset>('/api/datasets/' + id)
  const data = dataset.data
  const trainCounts = data?.distribution.map(row => row.train_samples) || []
  return <>
    <Heading eyebrow="Model research" title="Dataset Workshop">Explore the real 28 × 28 glyphs and the class distributions behind the classifiers.</Heading>
    <div className="tools tabs" aria-label="Select dataset"><button aria-pressed={id === 'emnist'} onClick={() => setId('emnist')}>EMNIST ByClass</button><button aria-pressed={id === 'mnist'} onClick={() => setId('mnist')}>MNIST</button></div>
    {dataset.error && <Notice error>{dataset.error}</Notice>}
    {!data && !dataset.error && <Busy>Reading dataset metadata</Busy>}
    {data && <>
      <section className="panel"><h2>{data.name}</h2><p>{id === 'emnist' ? 'ByClass includes digits, capitals, and lowercase characters. Several labels share similar handwritten shapes.' : 'MNIST is a collection of handwritten digits from 0 to 9.'}</p>
        <dl className="metric-grid">{[['Classes', data.characters.length], ['Experiment training', data.training], ['Validation', data.validation], ['Independent test', data.test]].map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value.toLocaleString()}</dd></div>)}</dl>
      </section>
      <section className="panel"><h2>Handwritten class gallery</h2>{!Object.keys(data.samples).length && <Notice>Raw IDX images are unavailable locally. See the README for dataset setup.</Notice>}
        <div className="gallery">{data.characters.map(symbol => <figure key={symbol}>{data.samples[symbol] ? <img src={data.samples[symbol]} alt={`Handwritten ${symbol} from ${data.name}`} /> : <span aria-label="Sample unavailable">—</span>}<figcaption>{symbol}</figcaption></figure>)}</div>
      </section>
      <section className="panel"><h2>Class distribution</h2>{data.distribution.length ? <>
        <div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={data.distribution}><CartesianGrid stroke="var(--line)" strokeDasharray="3 4" /><XAxis dataKey="character" stroke="var(--muted)" /><YAxis stroke="var(--muted)" /><Tooltip /><Legend /><Bar fill={sage} dataKey="train_samples" name="Official training pool" /><Bar fill={brass} dataKey="test_samples" name="Official test" /></BarChart></ResponsiveContainer></div>
        <p>In the official training pool, the largest class has {(Math.max(...trainCounts) / Math.min(...trainCounts)).toFixed(2)} times as many examples as the smallest. Macro F1 gives each class equal weight. V3 upweights rare classes during fine-tuning.</p>
        <details><summary>View distribution as a table</summary><div className="table-scroll matrix-scroll"><table><thead><tr><th>Class</th><th>Official training pool</th><th>Official test</th></tr></thead><tbody>{data.distribution.map(row => <tr key={row.character}><th scope="row">{row.character}</th><td>{row.train_samples.toLocaleString()}</td><td>{row.test_samples.toLocaleString()}</td></tr>)}</tbody></table></div></details></> : <p className="muted">Class counts are unavailable without the local label files.</p>}
      </section>
      <section className="panel"><h2>Preparation and sources</h2><p>EMNIST IDX examples are transposed to match the orientation used during training. Recognizing a user image additionally involves grayscale conversion, ink polarity detection, thresholding, cropping, resizing, and centering.</p><div className="actions"><a className="button" href="https://www.nist.gov/itl/products-and-services/emnist-dataset" target="_blank" rel="noreferrer">NIST EMNIST</a><a className="button" href="https://huggingface.co/datasets/ylecun/mnist" target="_blank" rel="noreferrer">MNIST dataset</a></div></section>
    </>}
  </>
}

