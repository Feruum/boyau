// Run with Node and Playwright. All requests are intercepted, no live service.
const assert = require('node:assert/strict')
const path = require('node:path')
const { chromium } = require('playwright')

// Effect settings of a job made before they existed.
const plain = {
  brush: 'classic', texture: 'none', texture_amount: 0.5, outline: 0,
  ornament: 0, steady: 0, boil: 0, light: 0, hold: 1,
}
const effectsOf = (body) =>
  Object.fromEntries(Object.keys(plain).map((k) => [k, body.settings[k]]))
const green = Buffer.from('UklGRiIAAABXRUJQVlA4TBYAAAAvn0AWAAfQ/4j+hwFICP//KxH9Tw0C', 'base64')

async function checkStyle(browser, lang, width) {
  const page = await browser.newPage({ viewport: { width, height: 844 } })
  page.setDefaultTimeout(4000)
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  const look = {
    brush: 'watercolor', texture: 'paper', texture_amount: 0.5, outline: 0.8,
    ornament: 0.6, steady: 0.6, boil: 0.35, light: 0.8, hold: 2,
  }
  const presets = {
    steppe: { ru: 'Степь', kk: 'Дала', palette: ['#201a37', '#ae7958', '#fff1cb'] },
    ink: { ru: 'Тушь', kk: 'Тушь', palette: ['#0a1019', '#48525c', '#fff8eb'], look },
  }
  const job = {
    id: 'test', expires: Date.now() / 1000 + 600, status: 'draft', info: { duration: 8 },
    settings: { start: 1, end: 3, fps: 10, mode: 'range', quality: 'draft', style: 'steppe',
      palette: null, dab: 4, contrast: 1, saturation: 1, edge: 1 },
    selected: [],
    state: { frames: { count: 5, width: 160, height: 90, fps: 10 },
      subjects: [{ id: 1, color: '#ff2244' }], checks: [], loops: [], exports: [] },
  }
  const asked = []
  let reply = 'busy', held, submitted
  await page.route('**/*', async (route) => {
    const url = new URL(route.request().url()).pathname
    if (url === '/api/session') return route.fulfill({ json: { csrf: 'token', presets } })
    if (url === '/api/jobs/test/look') {
      assert.equal(route.request().headers()['x-csrf-token'], 'token')
      asked.push(route.request().postDataJSON())
      if (reply === 'busy') {
        reply = 'green'
        return route.fulfill({ status: 429, json: { error: 'busy_preview' } })
      }
      if (reply === 'hold') return (held = route)
      if (reply === 'fail') return route.fulfill({ status: 204 })
      return route.fulfill({ contentType: 'image/webp', body: green })
    }
    if (route.request().method() === 'POST') {
      submitted = route.request().postDataJSON()
      return route.fulfill({ json: { id: job.id } })
    }
    if (url === '/api/jobs/test') return route.fulfill({ json: job })
    if (url.includes('/file/')) {
      const shape = url.includes('/frames/')
        ? '<rect width="160" height="90" fill="#769993"/>'
        : '<rect width="160" height="90" fill="black"/><ellipse cx="80" cy="45" rx="35" ry="35" fill="white"/>'
      return route.fulfill({ contentType: 'image/svg+xml',
        body: `<svg xmlns="http://www.w3.org/2000/svg" width="160" height="90">${shape}</svg>` })
    }
    return route.fulfill({ path: path.join(__dirname, '../../web', url === '/' ? 'index.html' : url) })
  })
  await page.addInitScript((lang) => {
    localStorage.job = 'test'
    localStorage.lang = lang
  }, lang)
  await page.goto('http://boyau.test/')
  await page.click('#next')
  const isGreen = () => page.waitForFunction(() => {
    const c = document.querySelector('#preview')
    return c.getContext('2d').getImageData(c.width / 2, c.height / 2, 1, 1).data.join() === '0,255,0,255'
  })
  const pixel = () => page.locator('#preview').evaluate((c) =>
    c.getContext('2d').getImageData(c.width / 2, c.height / 2, 1, 1).data.join())
  const values = async () => Object.fromEntries(await Promise.all(Object.keys(plain).map(
    async (k) => [k, ['brush', 'texture'].includes(k) ? await page.inputValue('#' + k) : +(await page.inputValue('#' + k))])))
  // A busy server is asked again.
  await isGreen()
  assert.equal(asked.length, 2)
  assert.deepEqual(await values(), plain)
  assert.ok(await page.isHidden('#strength'))
  await page.click('#ink')
  assert.deepEqual(await values(), look)
  assert.ok(await page.isVisible('#strength'))
  await isGreen()
  assert.deepEqual(effectsOf(asked.at(-1)), look)
  assert.deepEqual(asked.at(-1).subjects, [1])
  assert.equal(asked.at(-1).frame, 0)
  // A preset without a look leaves the effects alone.
  await page.click('#steppe')
  assert.deepEqual(await values(), look)
  await isGreen()
  // An answer to an older request is never drawn.
  reply = 'hold'
  await Promise.all([page.waitForRequest('**/look'), page.selectOption('#brush', 'flow')])
  await page.waitForTimeout(100)
  reply = 'fail'
  await page.press('#dab', 'ArrowRight')
  await held.fulfill({ contentType: 'image/webp', body: green }).catch(() => {})
  await page.waitForTimeout(500)
  assert.notEqual(await pixel(), '0,255,0,255')
  assert.equal(await page.textContent('#error'), '')
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width)
  await page.click('summary')
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width)
  if (process.env.SCREENSHOTS) {
    reply = 'green'
    await page.click('#ink')
    await isGreen()
    await page.screenshot({ path: path.join(process.env.SCREENSHOTS, `style-${lang}-${width}.png`), fullPage: true })
  }
  await page.selectOption('#hold', '3')
  await Promise.all([page.waitForResponse('**/api/jobs/test'), page.click('#render')])
  assert.equal(submitted.op, 'finish')
  assert.equal(submitted.settings.hold, 3)
  assert.equal(submitted.settings.texture, 'paper')
  assert.deepEqual(Object.keys(effectsOf(submitted)).filter((k) => submitted.settings[k] === undefined), [])
  assert.deepEqual(errors, [])
  await page.close()
}

// Animating on twos: the player holds the same entries as the exported files.
async function checkHold(browser) {
  const page = await browser.newPage({ reducedMotion: 'reduce' })
  page.setDefaultTimeout(4000)
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  const job = {
    id: 'test', expires: Date.now() / 1000 + 600, status: 'done', info: { duration: 8 },
    settings: { start: 0, end: 1, fps: 10, mode: 'range', hold: 2 }, selected: [1],
    state: { frames: { count: 5, width: 160, height: 90, fps: 10 },
      subjects: [{ id: 1, color: '#ff2244' }], checks: [], loops: [], exports: [{ name: 'frames.zip', bytes: 10 }] },
  }
  await page.route('**/*', (route) => {
    const url = new URL(route.request().url()).pathname
    if (url === '/api/session') return route.fulfill({ json: { presets: {} } })
    if (url === '/api/jobs/test') return route.fulfill({ json: job })
    if (url.includes('/file/')) {
      // The red level names the source frame.
      const red = url.includes('/painted/') ? Number(url.split('/').at(-1)) * 50 : 0
      return route.fulfill({ contentType: 'image/svg+xml',
        body: `<svg xmlns="http://www.w3.org/2000/svg" width="160" height="90"><rect width="160" height="90" fill="rgb(${red},0,0)"/></svg>` })
    }
    return route.fulfill({ path: path.join(__dirname, '../../web', url === '/' ? 'index.html' : url) })
  })
  await page.addInitScript(() => { localStorage.job = 'test' })
  await page.goto('http://boyau.test/')
  for (const [entry, frame] of [[0, 0], [1, 0], [2, 2], [3, 2], [4, 4]]) {
    await page.locator('#seek').evaluate((el, v) => {
      el.value = v
      el.dispatchEvent(new Event('input'))
    }, entry)
    await page.waitForFunction(([n, red]) => {
      return document.querySelector('#num').value.startsWith(n + ' /') &&
        document.querySelector('#after').getContext('2d').getImageData(5, 5, 1, 1).data[0] === red
    }, [entry + 1, frame * 50])
  }
  assert.deepEqual(errors, [])
  await page.close()
}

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
    // A preview is not a submission. An empty answer keeps the approximation.
    if (url === '/api/jobs/test/look') return route.fulfill({ status: 204 })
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
        assert.deepEqual(effectsOf(submitted), plain)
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
      assert.deepEqual(effectsOf(submitted), plain)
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

async function checkBackground(browser, lang) {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, reducedMotion: 'reduce' })
  page.setDefaultTimeout(4000)
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  const job = {
    id: 'test', expires: Date.now() / 1000 + 600, status: 'done', info: { duration: 8 },
    settings: { start: 0, end: 1, fps: 10, mode: 'range' }, selected: [1],
    state: { frames: { count: 5, width: 160, height: 90, fps: 10 },
      subjects: [{ id: 1, color: '#ff2244' }], checks: [], loops: [], exports: [{ name: 'frames.zip', bytes: 10 }] },
  }
  let uploaded, submitted
  await page.route('**/*', (route) => {
    const req = route.request(), url = new URL(req.url()).pathname
    if (url === '/api/session') return route.fulfill({ json: { presets: {}, csrf: 'token' } })
    if (url.endsWith('/background') || url.endsWith('/sound')) {
      assert.equal(req.method(), 'PUT')
      assert.equal(req.headers()['x-csrf-token'], 'token')
      uploaded = req.postDataBuffer()
      return route.fulfill({ json: { id: job.id } })
    }
    if (req.method() === 'POST') {
      submitted = req.postDataJSON()
      Object.assign(job.settings, submitted.settings)
      job.state.warnings = job.settings.sound === 'source' ? ['no_audio'] : []
      job.state.exports.length = 1
      if (job.settings.herd > 1) job.state.exports.push({ name: 'animation.webm', bytes: 50 })
      if (job.settings.background) job.state.exports.push({ name: 'video.mp4', bytes: 50 })
      return route.fulfill({ json: { id: job.id } })
    }
    if (url === '/api/jobs/test') return route.fulfill({ json: job })
    if (url.includes('/file/')) return route.fulfill({ contentType: 'image/webp', body: green })
    return route.fulfill({ path: path.join(__dirname, '../../web', url === '/' ? 'index.html' : url) })
  })
  await page.addInitScript((lang) => { localStorage.lang = lang; localStorage.job = 'test' }, lang)
  await page.goto('http://boyau.test/')
  const apply = async () => {
    await Promise.all([page.waitForResponse((r) => r.url().endsWith('/jobs/test') &&
      r.request().method() === 'GET'), page.click('#applyBg')])
    await page.waitForSelector('#applyBg:enabled')
    assert.equal(submitted.op, 'repaint')
  }
  assert.equal(await page.textContent('#scene h2'), lang === 'ru' ? 'Фон' : 'Ая')
  assert.ok(await page.isHidden('#movieOptions'))
  await page.selectOption('#bg', 'custom')
  await page.fill('#custom', '#123456')
  await page.press('#shadow', 'End')
  await apply()
  assert.deepEqual(submitted.settings, { aspect: null, repeat: 1, sound: 'none', background: '#123456', background_paint: true, shadow: 1, herd: 1, herd_spread: 0.5 })
  assert.equal(await page.locator('#surface').evaluate((el) => el.style.backgroundColor), 'rgb(18, 52, 86)')
  assert.match(await page.locator('.links a').first().textContent(), /video.mp4/)
  await page.selectOption('#bg', 'photo')
  assert.ok(await page.isDisabled('#applyBg'))
  const [picker] = await Promise.all([page.waitForEvent('filechooser'), page.click('#choosePhoto')])
  await picker.setFiles({ name: 'land.webp', mimeType: 'image/webp', buffer: green })
  if (process.env.SCREENSHOTS)
    await page.locator('#viewer').screenshot({ path: path.join(process.env.SCREENSHOTS, lang + '-background.png') })
  await page.uncheck('#paintPhoto')
  assert.equal(await page.locator('#scene h2').last().textContent(), lang === 'ru' ? 'Стадо' : 'Табын')
  await page.press('#herd', 'End')
  await page.press('#herd_spread', 'Home')
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390)
  await apply()
  assert.deepEqual(uploaded, green)
  assert.deepEqual(submitted.settings, { aspect: null, repeat: 1, sound: 'none', background: 'photo', background_paint: false, shadow: 1, herd: 12, herd_spread: 0 })
  assert.equal(await page.inputValue('#herd'), '12')
  assert.ok(await page.isHidden('#split'))
  assert.match(await page.getAttribute('#herdVideo', 'src'), /playback\/2/)
  assert.match(await page.locator('#surface').evaluate((el) => el.style.backgroundImage), /backdrop/)
  await page.selectOption('#bg', 'grid')
  await apply()
  assert.equal(submitted.settings.background, null)
  assert.match(await page.getAttribute('#herdVideo', 'src'), /playback\/1/)
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390)
  await page.press('#herd', 'Home')
  await apply()
  assert.ok(await page.isVisible('#split'))
  assert.equal(await page.locator('.links a').count(), 1)
  await page.selectOption('#bg', 'custom')
  await page.selectOption('#aspect', '9:16')
  await page.press('#repeat', 'End')
  await page.selectOption('#sound', 'file')
  assert.ok(await page.isDisabled('#applyBg'))
  const track = Buffer.from('test audio')
  await page.setInputFiles('#audioFile', { name: 'long'.repeat(20) + '.wav', mimeType: 'audio/wav', buffer: track })
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390)
  await apply()
  assert.deepEqual(uploaded, track)
  assert.equal(submitted.settings.repeat, 20)
  assert.equal(submitted.settings.aspect, '9:16')
  assert.equal(submitted.settings.sound, 'file')
  assert.match(await page.getAttribute('#herdVideo', 'src'), /playback\/1/)
  assert.ok(await page.locator('#herdVideo').evaluate(v => v.controls && v.muted))
  await page.selectOption('#sound', 'source')
  await apply()
  assert.equal(submitted.settings.sound, 'source')
  assert.match(await page.textContent('#movieOptions'), /нет звука|дыбыс жоқ/)
  assert.deepEqual(errors, [])
  await page.close()
}

async function run() {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM, args: ['--disable-gpu'] })
  try {
    await checkTiming(browser)
    await checkHold(browser)
    for (const lang of ['ru', 'kk'])
      for (const width of [390, 1280]) await checkStyle(browser, lang, width)
    await check(browser, 'ru', false, true, true, 1280)
    for (const lang of ['ru', 'kk']) {
      await checkBackground(browser, lang)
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
