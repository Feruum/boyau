// Run with Node and Playwright. All requests are intercepted, no live service.
const assert = require('node:assert/strict')
const path = require('node:path')
const { chromium } = require('playwright')

async function check(browser, lang, result, available, many = false, width = 390) {
  const page = await browser.newPage({
    viewport: { width, height: 844 },
    reducedMotion: 'reduce',
  })
  page.setDefaultTimeout(4000)
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  page.on('console', (msg) => {
    if (msg.type() === 'error') errors.push(msg.text())
  })
  const job = {
    id: 'test', expires: Date.now() / 1000 + 600, status: result ? 'done' : 'draft',
    info: { duration: 8 }, settings: { start: 1, end: 3, fps: 10, mode: 'range', quality: 'draft',
      style: 'steppe', dab: 2, contrast: 1, saturation: 1, edge: 1 },
    selected: result ? [1] : [],
    state: {
      frames: { count: 5, width: 160, height: 90, fps: 10 },
      subjects: [{ id: 1, color: '#ff2244' }], checks: [], loops: [],
      exports: result ? [{ name: 'frames.zip', bytes: 10 }] : [],
      shot: { start: 2, end: 7 }, warnings: ['shot_change', 'cuda_fallback'],
      device: 'mixed', tracker_available: available, tracker: 'none',
      points: result ? [{ subject: 1, x: 0.2, y: 0.2, positive: true, frame: 0 }] : [],
      points_applied: false,
    },
  }
  if (many) {
    job.state.subjects.push({ id: 2, color: '#22bbff' })
    if (result) {
      job.selected.push(2)
      job.state.checks = [0, 1, 2].map((frame) => ({
        subject: 2, frame, flagged: true,
        reasons: frame === 1 ? ['cut_by_frame', 'part_lost'] : ['cut_by_frame'],
      }))
    }
  }
  const presets = { steppe: { ru: 'Степь', kk: 'Дала', palette: ['#000000', '#888888', '#ffffff'] } }
  let submitted, release
  const gate = new Promise((resolve) => { release = resolve })
  await page.route('**/*', async (route) => {
    const url = new URL(route.request().url()).pathname
    if (url === '/api/session') return route.fulfill({ json: { presets } })
    if (url === '/api/jobs/test/points' || route.request().method() === 'POST') {
      submitted = route.request().postDataJSON()
      return route.fulfill({ json: { id: job.id } })
    }
    if (url === '/api/jobs/test') return route.fulfill({ json: job })
    if (url.includes('/file/')) {
      if (many) {
        const id = new URL(route.request().url()).searchParams.get('subject')
        const x = id === '2' ? 100 : 20
        const color = url.includes('/painted/') ? (id === '2' ? 'blue' : 'red') : 'white'
        const rect = url.includes('/frames/') ? '<rect width="160" height="90" fill="green"/>' :
          `<rect x="${x}" width="40" height="90" fill="${color}"/>`
        return route.fulfill({ contentType: 'image/svg+xml',
          body: `<svg xmlns="http://www.w3.org/2000/svg" width="160" height="90">${rect}</svg>` })
      }
      if (url.endsWith('/1')) await gate
      const color = url.endsWith('/1') ? 'white' : 'black'
      return route.fulfill({ contentType: 'image/svg+xml',
        body: `<svg xmlns="http://www.w3.org/2000/svg" width="160" height="90"><rect width="160" height="90" fill="${color}"/></svg>` })
    }
    return route.fulfill({ path: path.join(__dirname, '../../web', url === '/' ? 'index.html' : url) })
  })
  await page.addInitScript((lang) => {
    localStorage.job = 'test'
    localStorage.lang = lang
  }, lang)
  await page.goto('http://boyau.test/')
  await page.waitForSelector('#mark-yes')
  assert.equal(await page.title(), 'Boyau')
  assert.equal(await page.isDisabled('#mark-yes'), !available)
  const notices = (await page.locator('.notice').allTextContents()).join(' ')
  assert.match(notices, /1\.20–1\.70/)
  assert.match(notices, /GPU \+ CPU/)
  assert.match(notices, lang === 'ru' ? /Сцена/ : /Көрініс/)
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width)
  if (many) {
    const pixels = async (selector) => {
      await page.waitForFunction((selector) => {
        const c = document.querySelector(selector)
        return c?.getContext('2d').getImageData(40, 45, 1, 1).data[3]
      }, selector)
      return page.locator(selector).evaluate((c) =>
        [40, 80, 120].map((x) => [...c.getContext('2d').getImageData(x, 45, 1, 1).data]))
    }
    if (result) {
      assert.deepEqual(await pixels('#after'), [[255, 0, 0, 255], [0, 0, 0, 0], [0, 0, 255, 255]])
      assert.deepEqual((await pixels('#compare'))[0], [0, 128, 0, 255])
      const clip = () => page.locator('#compare').evaluate((el) => el.style.clipPath)
      assert.equal(await page.inputValue('#split'), '100')
      assert.match(await clip(), /100%\)$/)
      await page.press('#split', 'Home')
      assert.equal(await page.inputValue('#split'), '0')
      assert.doesNotMatch(await clip(), /100%/)
      await page.press('#split', 'ArrowRight')
      assert.match(await clip(), / 1%\)$/)
      await page.press('#split', 'End')
      assert.match(await clip(), /100%\)$/)
      if (process.env.SCREENSHOTS)
        await page.screenshot({ path: path.join(process.env.SCREENSHOTS, lang + '-result.png'), fullPage: true })
      assert.equal(await page.locator('details').count(), 1)
      assert.match(await page.textContent('#screen'), /№ 1–3/)
      await page.press('summary', 'Enter')
      await page.click('[data-check]')
      assert.equal(await page.inputValue('#mframe'), '2')
      assert.equal(await page.getAttribute('#active-hero [value="2"]', 'aria-pressed'), 'true')
      await pixels('#mcanvas')
      await page.press('#mcanvas', 'Enter')
      await Promise.all([page.waitForResponse('**/api/jobs/test/points'), page.click('#mark-apply')])
      assert.equal(submitted.points.at(-1).subject, 2)
    } else {
      assert.ok(await page.isDisabled('#next'))
      await pixels('#pick')
      const box = await page.locator('#pick').boundingBox()
      const mask = () => page.click('#pick', { position: { x: box.width / 4, y: box.height / 2 } })
      await mask()
      assert.equal(await page.getAttribute('#s1', 'aria-pressed'), 'true')
      await mask()
      assert.ok(await page.isDisabled('#next'))
      await page.press('#s1', 'Space')
      await page.press('#s2', 'Enter')
      assert.equal(await page.locator('[id^="s"][aria-pressed=true]').count(), 2)
      if (process.env.SCREENSHOTS)
        await page.screenshot({ path: path.join(process.env.SCREENSHOTS, lang + '-pick.png'), fullPage: true })
      await page.click('#next')
      assert.deepEqual((await pixels('#preview')).map((p) => p[3]), [255, 0, 255])
      await page.reload()
      await pixels('#preview')
      if (width > 390) {
        await Promise.all([page.waitForResponse('**/api/jobs/test'), page.click('#render')])
        assert.equal(submitted.op, 'finish')
        assert.deepEqual(submitted.subjects, [1, 2])
        assert.deepEqual(errors, [])
        await page.close()
        return
      }
      await page.click('#back')
      await pixels('#pick')
      assert.equal(await page.locator('#active-hero button:visible').count(), 2)
      await page.click('#mark-yes')
      for (const id of [1, 2]) {
        await page.press(`#active-hero [value="${id}"]`, 'Enter')
        await page.press('#pick', 'Space')
      }
      await page.click('#next')
      await page.click('#render')
      await page.waitForSelector('#mark-yes')
      assert.deepEqual(submitted.points.map((p) => p.subject), [1, 2])
    }
    assert.deepEqual(submitted.subjects, [1, 2])
  } else if (available) {
    if (result) {
      assert.ok(await page.isEnabled('#mark-apply'))
      assert.match(await page.textContent('#mark-state'), /ещё не|әлі/)
    }
    await page.click('#mark-yes')
    const canvas = result ? '#mcanvas' : '#pick'
    await page.waitForFunction((id) => document.querySelector(id).getContext('2d').getImageData(0, 0, 1, 1).data[3], canvas)
    await page.press(result ? '#mframe' : '#frame', 'ArrowRight')
    await page.click(canvas)
    await page.press(canvas, 'Enter')
    assert.equal(await page.locator('#mark-list li').count(), Number(result))
    release()
    await page.waitForFunction((id) => document.querySelector(id).getContext('2d').getImageData(0, 0, 1, 1).data[0] > 200, canvas)
    await page.press(canvas, 'ArrowRight')
    await page.press(canvas, 'Space')
    await page.click(canvas)
    const points = await page.evaluate(() => JSON.parse(sessionStorage.marks).points)
    assert.deepEqual(points.slice(Number(result)).map((p) => p.frame), [1, 1])
    assert.equal(points.at(-2).x, 0.51)
    if (process.env.SCREENSHOTS)
      await page.screenshot({ path: path.join(process.env.SCREENSHOTS, lang + result + '.png'), fullPage: true })
    if (result) await page.click('#mark-off')
    await page.click(result ? '#restyle' : '#next')
    await page.click('#render')
    await page.waitForSelector('#mark-yes')
    assert.deepEqual(submitted.points, points)
  }
  assert.deepEqual(errors, [])
  await page.close()
}

async function checkTiming(browser) {
  const page = await browser.newPage()
  const timing = { final: 20, check: 15, loop: 5, paint: 20, export: 10 }
  await page.route('**/*', (route) => {
    const url = new URL(route.request().url()).pathname
    if (url === '/api/session') return route.fulfill({ json: {} })
    if (url === '/api/jobs/test') return route.fulfill({ json: {
      id: 'test', status: 'running', op: 'finish', stage: 'final',
      total: 10, done: 5, state: {}, live: { timing },
    } })
    return route.fulfill({ path: path.join(__dirname, '../../web', url === '/' ? 'index.html' : url) })
  })
  await page.addInitScript(() => { localStorage.job = 'test' })
  await page.goto('http://boyau.test/')
  assert.match(await page.textContent('#remaining'), /конца обработки.*60 с/)
  delete timing.loop
  await page.reload()
  assert.match(await page.textContent('#remaining'), /этапе.*10 с/)
  await page.close()
}

async function run() {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM, args: ['--disable-gpu'] })
  try {
    await checkTiming(browser)
    await check(browser, 'ru', false, true, true, 1280)
    for (const lang of ['ru', 'kk']) {
      await check(browser, lang, false, false)
      await check(browser, lang, false, true)
      await check(browser, lang, true, true)
      await check(browser, lang, false, true, true)
      await check(browser, lang, true, true, true)
    }
  } finally {
    await browser.close()
  }
}
run().catch((e) => { console.error(e); process.exitCode = 1 })
