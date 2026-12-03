import assert from 'node:assert/strict'
import { mkdir, readFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from '../frontend/node_modules/playwright/index.mjs'

const base = process.env.INKSENSE_BROWSER_URL || 'http://127.0.0.1:15173'
const root = fileURLToPath(new URL('../', import.meta.url))
const out = resolve(process.env.INKSENSE_BROWSER_MEDIA || join(root, 'runtime/v5-browser'))
const fixtureRoot = process.env.INKSENSE_BROWSER_FIXTURES || join(out, 'fixtures')
const executablePath = process.env.INKSENSE_CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe'
await mkdir(out, { recursive: true })
const browser = await chromium.launch({ executablePath, headless: true })
const context = await browser.newContext({ viewport: { width: 1440, height: 1040 }, deviceScaleFactor: 2, acceptDownloads: true })
await context.grantPermissions(['clipboard-read', 'clipboard-write'])
const page = await context.newPage()
page.setDefaultTimeout(30000)
const errors = []
page.on('pageerror', error => errors.push(error.message))
const role = (kind, name) => page.getByRole(kind, { name, exact: true })
const button = name => role('button', name)
const open = async name => role('navigation', 'Main navigation').getByRole('link', { name, exact: true }).click()
const visible = locator => locator.waitFor({ state: 'visible', timeout: 30000 })
let passed = 0
let characterModel = 'EMNIST CNN V3'
async function check(label, run) {
  await run()
  console.log('PASS', label)
  passed++
}

const outlines = {
  H: [[[.34,.20],[.34,.80]],[[.64,.21],[.64,.80]],[[.34,.49],[.64,.47]]],
  '4': [[[.56,.18],[.32,.57],[.67,.57]],[[.55,.39],[.55,.84]]],
  b: [[[.40,.17],[.40,.76]],[[.4,.54],[.53,.45],[.64,.49],[.67,.61],[.62,.74],[.50,.78],[.40,.72]]],
}
async function draw(glyph, brush) {
  const range = role('slider', 'Brush width')
  await range.fill(String(brush))
  const canvas = page.locator('canvas')
  await canvas.scrollIntoViewIfNeeded()
  const rect = await canvas.boundingBox()
  for (const strokes of outlines[glyph]) {
    const [first, ...rest] = strokes
    await page.mouse.move(rect.x + first[0]*rect.width, rect.y + first[1]*rect.height)
    await page.mouse.down()
    for (const [x,y] of rest) {
      await page.mouse.move(rect.x+x*rect.width, rect.y+y*rect.height,{ steps:9 })
    }
    await page.mouse.up()
  }
}
async function downloadFrom(label, filename) {
  const pending = page.waitForEvent('download')
  await button(label).click()
  const file = await pending
  if (filename) await file.saveAs(filename)
  return file
}
async function predict() {
  const pending = page.waitForResponse(response => response.url().endsWith('/api/predict') && response.request().method() === 'POST')
  await button('Recognize & save').click()
  const response = await pending
  assert.equal(response.status(), 200)
  return response.json()
}

try {
  const health = await (await page.request.get(base + '/api/health')).json()
  if (health.production_model === 'v5') characterModel = 'EMNIST CNN V5'
  await page.goto(base)
  await check('Notebook home, working API and screenshot', async () => {
    await visible(page.getByText('Local API online', { exact: true }))
    await visible(page.getByText('86.33%', { exact: true }))
    await page.screenshot({ path: join(out, 'home.png'), fullPage: true, scale:'css' })
    await page.goto(base + '/#/character')
    await visible(role('heading', 'Write'))
  })
  await check('Actual DPR 2 pointer drawings, thin and thick brush, clean exports and undo', async () => {
    for (const symbol of ['H','4','b']) {
      const folder = join(fixtureRoot, 'browser', 'u' + symbol.codePointAt(0).toString(16).padStart(4,'0'))
      await mkdir(folder, { recursive:true })
      for (const brush of [6,34]) {
        await draw(symbol,brush)
        await downloadFrom('Download canvas PNG', join(folder, `pointer-${brush}.png`))
        await button('Clear canvas').click()
      }
    }
    await button('Undo').click()
    await button('Redo').click()
    await draw('H', 21)
    const file = await downloadFrom('Download canvas PNG', join(out, 'canvas-export.png'))
    const bytes = await readFile(await file.path())
    const pixelProbe = await page.evaluate(async encoded => {
      const image = new Image()
      image.src = 'data:image/png;base64,' + encoded
      await image.decode()
      const canvas = document.createElement('canvas')
      canvas.width = image.width
      canvas.height = image.height
      const context = canvas.getContext('2d')
      context.drawImage(image, 0, 0)
      const pixels = context.getImageData(0, 0, image.width, image.height).data
      const corners = [[0,0],[13,33],[300,15],[image.width-4,image.height-4]].map(([x,y]) => Array.from(pixels.slice((y*image.width+x)*4,(y*image.width+x)*4+4)))
      return { width:image.width, height:image.height, corners, containsInk:pixels.some((value,index) => index%4 === 0 && value < 100) }
    }, bytes.toString('base64'))
    assert.deepEqual([pixelProbe.width,pixelProbe.height],[1600,health.recognition_version === 'v5' ? 800 : 1000])
    assert.ok(pixelProbe.corners.every(pixel => pixel.every(channel => channel === 255)), JSON.stringify(pixelProbe))
    assert.ok(pixelProbe.containsInk)
    await page.getByLabel('Guides', { exact: true }).uncheck()
    const noGuides = await downloadFrom('Download canvas PNG')
    assert.deepEqual(await readFile(await noGuides.path()), bytes)
    await page.getByLabel('Guides', { exact: true }).check()
    const placement = page.getByLabel('Placement box', { exact:true })
    if (await placement.count()) {
      await placement.check()
      assert.deepEqual(await readFile(await (await downloadFrom('Download canvas PNG')).path()), bytes)
    }
  })
  await check('Real inference for every mode, Grad-CAM and a labeled correction', async () => {
    for (const [mode, allowed] of Object.entries({ all:/^[A-Za-z0-9]$/, digits:/^[0-9]$/, uppercase:/^[A-Z]$/, lowercase:/^[a-z]$/, letters:/^[A-Za-z]$/ })) {
      await role('combobox', 'Recognition mode').selectOption(mode)
      const result = await predict()
      assert.match(result.prediction, allowed)
      assert.ok(result.normalized_input.startsWith('data:image/png'))
      if (mode === 'digits') assert.equal(result.model, 'MNIST CNN V1')
      else assert.ok(result.model.startsWith(characterModel))
    }
    await role('combobox', 'Recognition mode').selectOption('all')
    await role('combobox', 'Recognition pipeline').selectOption('baseline')
    assert.equal((await predict()).model, 'EMNIST CNN V3')
    await role('combobox', 'Recognition pipeline').selectOption('production')
    await predict()
    await visible(page.getByAltText('Exact normalized model input'))
    await page.getByText('Inspect Grad-CAM', { exact: true }).click()
    await visible(page.getByAltText('Grad-CAM activation over the normalized character'))
    assert.equal(await page.getByText('Selected-class probability', {exact:true}).count(),0)
    await page.screenshot({ path: join(out, 'write.png'), fullPage: true, scale:'css' })
    await page.getByRole('button', { name:/Use . as the correct character/ }).first().click()
    await role('textbox', 'Correct character').fill('H')
    await role('combobox', 'Sample set').selectOption('heldout')
    await button('Save labeled sample').click()
    await visible(page.getByText('Saved “H” to the held-out set.'))
    const file = await downloadFrom('Export analysis')
    assert.equal(file.suggestedFilename(), 'inksense-analysis.json')
  })
  await check('Writing controls and canvas fit a 1366 x 768 desktop', async () => {
    await page.setViewportSize({ width:1366,height:768 })
    await page.evaluate(() => window.scrollTo(0,0))
    for (const element of [page.locator('canvas'),button('Recognize & save'),role('slider','Brush width'),role('combobox','Recognition mode')]) {
      const box=await element.boundingBox()
      assert.ok(box && box.y >= 0 && box.y + box.height <= 768, JSON.stringify(box))
    }
    await page.screenshot({path:join(out,'write-compact.png'),scale:'css'})
    await page.setViewportSize({ width:1440,height:1040 })
  })
  await check('Out-of-order real live responses cannot overwrite a newer mode', async () => {
    await role('combobox', 'Recognition mode').selectOption('digits')
    let release
    let captured
    const gate = new Promise(resolve => { release = resolve })
    const intercepted = new Promise(resolve => { captured = resolve })
    await page.route('**/api/predict', async route => {
      if (route.request().postData()?.includes('name="mode"\r\n\r\ndigits')) {
        const response = await route.fetch()
        captured()
        await gate
        await route.fulfill({ response })
      } else await route.continue()
    })
    try {
      await page.getByLabel('Live preview', { exact:true }).check()
      let timer
      await Promise.race([intercepted, new Promise((_, reject) => { timer = setTimeout(() => reject(new Error('No delayed request')), 12000) })])
      clearTimeout(timer)
      await role('combobox', 'Recognition mode').selectOption('uppercase')
      await visible(page.getByText(characterModel, {exact:true}))
      const ready = page.waitForResponse(response => response.request().postData()?.includes('name="mode"\r\n\r\ndigits'))
      release()
      await ready
      assert.equal(await page.getByText('MNIST CNN V1', {exact:true}).count(),0)
      await page.getByLabel('Live preview', { exact:true }).uncheck()
    } finally {
      release()
      await page.unrouteAll({ behavior:'wait' })
    }
  })
  await check('Scan upload, blank and invalid responses, and pipeline', async () => {
    await open('Scan')
    const exported = join(out,'canvas-export.png')
    const blank = await page.evaluate(() => {
      const canvas = document.createElement('canvas')
      const context = canvas.getContext('2d')
      context.fillStyle = '#fff'
      context.fillRect(0,0,canvas.width,canvas.height)
      return canvas.toDataURL('image/png').split(',')[1]
    })
    await page.getByLabel('Choose an image', {exact:true}).setInputFiles({name:'empty.png',mimeType:'image/png',buffer:Buffer.from(blank,'base64')})
    await button('Analyze image').click()
    await visible(page.getByText('Blank or low-contrast image', {exact:true}))
    await page.getByLabel('Replace image', {exact:true}).setInputFiles({name:'invalid.png',mimeType:'image/png',buffer:Buffer.from('invalid')})
    await button('Analyze image').click()
    await visible(page.getByText('The upload could not be decoded as an image.', {exact:true}))
    await page.getByLabel('Replace image', {exact:true}).setInputFiles(exported)
    await button('Analyze image').click()
    await visible(role('heading', 'Preprocessing pipeline'))
    await button('normalized').click()
    await visible(page.getByAltText('normalized preprocessing output'))
  })
  await check('Real TrOCR transcription of browser-rendered handwriting and PDF export', async () => {
    await open('Transcribe')
    const documentImage = await page.evaluate(() => {
      const canvas = document.createElement('canvas')
      canvas.width=620; canvas.height=95
      const context=canvas.getContext('2d')
      context.fillStyle='#fff'; context.fillRect(0,0,620,95)
      context.fillStyle='#000'; context.font='50px "Segoe Script"'
      context.fillText('The quick brown fox',20,65)
      return canvas.toDataURL('image/png').split(',')[1]
    })
    await page.getByLabel('Choose a handwriting image', {exact:true}).setInputFiles({name:'line.png',mimeType:'image/png',buffer:Buffer.from(documentImage,'base64')})
    const pending = page.waitForResponse(response => response.url().endsWith('/api/text'), {timeout:120000})
    await button('Transcribe & save').click()
    const response = await pending
    assert.equal(response.status(),200)
    const transcription = (await response.json()).text
    assert.match(transcription,/quick brown fox/i)
    await role('textbox','Editable transcript').fill('The quick brown fox')
    assert.equal((await downloadFrom('PDF')).suggestedFilename(),'inksense-transcript.pdf')
  })
  await check('Batch results, CSV, local history and Intelligence dataset access', async () => {
    await open('Batch')
    await page.getByLabel('Choose character images',{exact:true}).setInputFiles(join(out,'canvas-export.png'))
    await button('Run queue').click()
    await visible(page.getByRole('cell',{name:/Complete/}))
    assert.equal((await downloadFrom('CSV')).suggestedFilename(),'inksense-batch.csv')
    await open('Library')
    await visible(role('heading','Library'))
    await visible(page.getByRole('cell',{name:'Batch Recognition',exact:true}).first())
    const report = await page.request.get(base+'/api/history/export/json')
    assert.ok((await report.json()).some(entry => entry.kind === 'batch'))
    await open('Intelligence')
    if (characterModel === 'EMNIST CNN V5') await visible(role('heading','V4 and V5 application evaluation'))
    await role('link','Dataset Workshop').click()
    await visible(role('heading','Handwritten class gallery'))
    assert.equal(await page.locator('.gallery img').count(),62)
  })
  await check('Keyboard theme toggle, tablet and mobile layouts, and screenshots', async () => {
    await page.setViewportSize({width:900,height:1024})
    await open('Settings')
    await role('combobox','Theme').selectOption('dark')
    assert.equal(await page.locator('html').getAttribute('data-theme'),'dark')
    await page.setViewportSize({width:390,height:850})
    await button('Open navigation').click()
    await open('Write')
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
    await page.screenshot({path:join(out,'write-mobile-dark.png'),fullPage:true,scale:'css'})
    const toggle=button('Use light theme')
    await toggle.focus()
    await page.keyboard.press('Enter')
    assert.equal(await page.locator('html').getAttribute('data-theme'),'light')
  })
  assert.deepEqual(errors,[])
  console.log(`${passed} browser scenarios passed`)
} finally {
  await browser.close()
}

