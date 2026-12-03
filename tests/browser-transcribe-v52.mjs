import assert from 'node:assert/strict'
import { join } from 'node:path'
import { chromium } from '../frontend/node_modules/playwright/index.mjs'

const base = process.env.INKSENSE_BROWSER_URL || 'http://127.0.0.1:5173'
const originals = process.env.INKSENSE_DOCUMENT_REGRESSION_DIR
assert.ok(originals, 'Set INKSENSE_DOCUMENT_REGRESSION_DIR to the private recovered uploads')
const executablePath = process.env.INKSENSE_CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe'
const browser = await chromium.launch({ executablePath, headless: true })

try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1040 } })
  const pageErrors = []
  page.on('pageerror', error => pageErrors.push(error.message))
  await page.goto(base)
  await page.getByRole('navigation', { name: 'Main navigation' }).getByRole('link', { name: 'Transcribe', exact: true }).click()
  const layout = page.getByRole('combobox', { name: 'Document layout' })
  const transcript = page.getByRole('textbox', { name: 'Editable transcript' })
  const button = name => page.getByRole('button', { name, exact: true })
  const choose = id => page.locator('input[type=file]').setInputFiles(join(originals, 'upload-' + id + '.png'))
  async function submit(buttonName, path) {
    const pending = page.waitForResponse(response => response.url().endsWith(path) && response.request().method() === 'POST',
      { timeout: 120000 })
    await button(buttonName).click()
    const response = await pending
    assert.equal(response.status(), 200, await response.text())
    return response.json()
  }
  async function transcribe(expected, ignoreCase = false) {
    const result = await submit('Transcribe & save', '/api/text')
    assert.equal(ignoreCase ? result.text.toLowerCase() : result.text, expected)
    await page.waitForFunction(text => document.querySelector('.transcript').value === text, result.text)
    assert.equal(await transcript.inputValue(), result.text)
    return result
  }

  await choose(67)
  await page.getByAltText('Original document preview', { exact: true }).waitFor()
  const sentence = await transcribe('InkSense can transcribe handwritten notes .')
  assert.ok(sentence.cleanup.ruling_lines > 0)
  await page.getByAltText('Cleaned document preview', { exact: true }).waitFor()
  await button('Original').click()
  await page.getByAltText('Original document preview', { exact: true }).waitFor()
  await button('Cleaned').click()
  await page.getByAltText('Cleaned document preview', { exact: true }).waitFor()
  console.log('PASS original and cleaned previews with exact recovered ruled sentence')

  await choose(69)
  const fallback = await transcribe('milk\nbread\napples', true)
  assert.equal(fallback.auto_page, true)
  await page.getByText('Multiple lines detected and transcribed in reading order.', { exact: true }).waitFor()
  await layout.selectOption('page')
  const detected = await submit('Detect lines', '/api/text/segments')
  assert.equal(detected.boxes.length, 3)
  assert.ok(detected.cleanup.frame.some(Boolean))
  assert.equal(await page.locator('.outline.numbered').count(), 3)
  const manualLeft = page.getByRole('group', { name: 'Line 1' }).getByRole('spinbutton', { name: 'Left' })
  await manualLeft.fill('0')
  const explicitPage = await transcribe('milk\nbread\napples', true)
  assert.equal(explicitPage.boxes[0][0], 0)
  assert.equal(explicitPage.auto_page, false)
  console.log('PASS grocery list in the default mode, page detection, edited regions and reading order')

  await choose(68)
  await transcribe('Please review the report\nbefore the final release .')
  await layout.selectOption('line')
  await choose(65)
  await transcribe('The quick brown fox jumps over the lazy dog .')
  assert.deepEqual(pageErrors, [])
  console.log('PASS both previously successful original uploads')
} finally {
  await browser.close()
}
