import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from '../frontend/node_modules/playwright/index.mjs'

const root = fileURLToPath(new URL('../', import.meta.url))
const base = process.env.INKSENSE_BROWSER_URL || 'http://127.0.0.1:5173'
const output = resolve(process.env.INKSENSE_BROWSER_MEDIA || join(root, 'runtime/v51-browser'))
const recovered = process.env.INKSENSE_SCAN_REGRESSION_DIR
const demos = join(root, 'assets/demos')
const manifest = JSON.parse(await readFile(join(demos, 'manifest.json'), 'utf8'))
const executablePath = process.env.INKSENSE_CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe'
await mkdir(output, { recursive: true })
const browser = await chromium.launch({ executablePath, headless: true })

try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1100 } })
  const errors = []
  const evidence = []
  page.on('pageerror', error => errors.push(error.message))
  await page.addInitScript(() => {
    const send = window.fetch.bind(window)
    window.fetch = async (url, options) => {
      if (String(url).endsWith('/api/predict') && options?.body instanceof FormData) {
        const form = options.body
        const digest = await crypto.subtle.digest('SHA-256', await form.get('file').arrayBuffer())
        window.lastScanUpload = {
          mode: form.get('mode'), kind: form.get('kind'), cleanup: form.get('scan_cleanup'),
          save: form.get('save'), sha256: Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join(''),
        }
      }
      return send(url, options)
    }
  })
  await page.goto(base)
  await page.getByRole('navigation', { name: 'Main navigation' }).getByRole('link', { name: 'Scan', exact: true }).click()
  const cleanup = page.getByRole('combobox', { name: 'Scan cleanup' })
  const mode = page.getByRole('combobox', { name: 'Recognition mode' })
  assert.equal(await cleanup.inputValue(), 'auto')
  assert.equal(await mode.inputValue(), 'all')

  async function analyze(file, { expectedContent, requestedMode = 'all', option = 'auto' } = {}) {
    if (file) await page.locator('input[type=file]').setInputFiles(file)
    const responsePromise = page.waitForResponse(response =>
      response.url().endsWith('/api/predict') && response.request().method() === 'POST')
    await page.getByRole('button', { name: 'Analyze image', exact: true }).click()
    const response = await responsePromise
    const upload = await page.evaluate(() => window.lastScanUpload)
    assert.equal(upload.mode, requestedMode)
    assert.equal(upload.kind, 'image')
    assert.equal(upload.cleanup, option)
    assert.equal(upload.save, 'true')
    if (expectedContent) {
      assert.equal(upload.sha256, createHash('sha256').update(expectedContent).digest('hex'),
        'Browser should send the original untouched PNG bytes')
    }
    return { httpStatus: response.status(), result: await response.json() }
  }

  for (const asset of manifest.items) {
    const item = asset.scan_default || asset
    const file = join(demos, asset.filename)
    const { httpStatus, result } = await analyze(file, { expectedContent: await readFile(file) })
    assert.equal(httpStatus, item.http_status, asset.filename)
    assert.equal(result.prediction ?? null, item.actual, asset.filename)
    if (httpStatus === 200) {
      assert.ok(Math.abs(result.confidence - item.confidence) < 1e-5, asset.filename)
      assert.equal(result.input_profile, item.preprocessing.profile, asset.filename)
      assert.deepEqual(result.scan_cleanup, item.preprocessing.cleanup, asset.filename)
    }
    evidence.push({ filename: asset.filename, http_status: httpStatus, prediction: result.prediction ?? null, confidence: result.confidence })
  }

  if (recovered) {
    const samples = JSON.parse(await readFile(join(recovered, 'source.json'), 'utf8').then(s => s.replace(/^\uFEFF/, '')))
    for (const item of samples) {
      const file = join(recovered, 'upload-' + item.id + '.png')
      const { httpStatus, result } = await analyze(file, { expectedContent: await readFile(file) })
      assert.equal(httpStatus, 200, String(item.id))
      assert.equal(result.prediction, item.label, String(item.id))
      evidence.push({ history_id: item.id, prediction: result.prediction, confidence: result.confidence })
    }
    await page.getByRole('button', { name: 'cleaned', exact: true }).click()
    await page.getByAltText('cleaned preprocessing output').waitFor()
    await page.getByRole('button', { name: 'normalized', exact: true }).click()
    await page.getByRole('slider', { name: 'Zoom', exact: true }).fill('5')
    assert.equal(await page.getByAltText('normalized preprocessing output').evaluate(node => node.style.scale), '5')

    await cleanup.selectOption('off')
    const off = await analyze(null, { option: 'off' })
    assert.equal(off.result.prediction, samples.at(-1).history.prediction)
    assert.ok(!off.result.preprocessing.cleaned)

    await cleanup.selectOption('frame')
    await mode.selectOption('digits')
    const frame = await analyze(null, { option: 'frame', requestedMode: 'digits' })
    assert.equal(frame.result.prediction, samples.at(-1).label)
    assert.equal(frame.result.model, 'MNIST CNN V1')
    assert.equal(frame.result.scan_cleanup.option, 'frame')
  }

  await cleanup.selectOption('auto')
  await mode.selectOption('all')
  const file = join(demos, 'character-scan', 'uppercase-H.png')
  const clean = await analyze(file)
  await page.getByRole('button', { name: 'Rotate 90°', exact: true }).click()
  await page.getByRole('button', { name: 'Crop', exact: true }).click()
  await page.getByRole('slider', { name: 'Left edge', exact: true }).fill('10')
  const edited = await analyze()
  assert.equal(edited.httpStatus, 200)
  assert.ok(edited.result.dimensions[0] < clean.result.dimensions[1])
  assert.equal(edited.result.dimensions[1], clean.result.dimensions[0])
  assert.notEqual(edited.result.normalized_input, clean.result.normalized_input)
  assert.deepEqual(errors, [])
  await writeFile(join(output, 'scan-browser.json'), JSON.stringify(evidence, null, 2) + '\n')
  console.log('PASS Scan defaults and unchanged original PNG uploads for all 29 demo assets, including document probes')
  if (recovered) console.log('PASS six recovered screenshots, cleaned stage, zoom, cleanup settings and digit mode')
  console.log('PASS browser rotation and manual crop affect input dimensions and model tensor')
} finally {
  await browser.close()
}

