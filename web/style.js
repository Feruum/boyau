import {
  $,
  lang,
  t,
  button,
  options,
  slide,
  image,
  point,
  maskCanvas,
  canvas,
  warn,
} from './common.js'
import { marks, stored, sharp, canTrack } from './marks.js'

const hero = t('Герой', 'Кейіпкер'),
  frameLabel = t('Кадр', 'Кадр')
export function pick({ view, page, job, file, show, submit, handle }) {
  const { subjects, frames } = job.state
  const back = button('back', t('Изменить отрывок', 'Үзіндіні өзгерту'))
  if (!subjects.length) {
    page(
      2,
      t('Герой не найден', 'Кейіпкер табылмады'),
      `<div class="panel stack center"><p>${t('Попробуйте отрывок, где герой виден целиком.', 'Кейіпкер толық көрінетін үзіндіні таңдаңыз.')}</p>${back}</div>`,
    )
    $('back').onclick = () => show('range')
    return
  }
  const signal = page(
    2,
    t('Выберите героя', 'Кейіпкерді таңдаңыз'),
    `
    <div class="grid"><div class="panel stack">
      <div class="stack" id="markbar"></div>
      <div class="stage"><canvas id="pick" aria-label="${t('Кадр', 'Кадр')}" width="${frames.width}" height="${frames.height}"></canvas></div>
      ${slide('frame', frameLabel, 1, frames.count, 1, 1)}
    </div><div class="stack"><div class="panel stack">
      <div class="row">${subjects.map((s) => `<button id="s${s.id}"><i class="dot"></i>${hero} ${s.id}</button>`).join('')}</div>
      ${button('next', t('Выбрать стиль', 'Мәнер таңдау'), true)}${back}
    </div><div class="panel stack" id="markpanel"></div></div></div>`,
    t(
      'Выберите одного или нескольких героев. Повторное нажатие на маску или номер снимает выбор.',
      'Бір немесе бірнеше кейіпкерді таңдаңыз. Таңдауды алып тастау үшін бетпердені немесе нөмірді қайта басыңыз.',
    ),
  )
  const c = $('pick'),
    ctx = c.getContext('2d'),
    scale = sharp(frames.width)
  c.width = frames.width * scale
  c.height = frames.height * scale
  ctx.scale(scale, scale)
  c.style.setProperty(
    '--display-width',
    (56 * frames.width) / frames.height + 'vh',
  )
  const selected = view.selection
  if (!selected.length && subjects.length === 1) selected.push(subjects[0].id)
  let masks = [],
    marking,
    version = 0
  function choose(s) {
    if (s) {
      const index = selected.indexOf(s.id)
      if (index < 0) {
        selected.push(s.id)
        view.subject = s.id
      } else selected.splice(index, 1)
    }
    if (!selected.includes(view.subject)) view.subject = selected[0]
    for (const item of subjects)
      $('s' + item.id).setAttribute('aria-pressed', selected.includes(item.id))
    $('next').disabled = !selected.length
    marking.update()
    draw()
  }
  let source, displayed
  function draw() {
    if (!source) return
    ctx.drawImage(source, 0, 0)
    masks.forEach(({ s, mask }) => {
      ctx.globalAlpha = selected.includes(s.id) ? 0.8 : selected.length ? 0.18 : 0.55
      ctx.drawImage(mask, 0, 0)
    })
    ctx.globalAlpha = 1
    marking.paint(ctx)
  }
  async function load() {
    displayed = null
    const v = ++version,
      i = +$('frame').value - 1
    $('frameOut').value = i + 1
    const img = await image(file('frames', i))
    const layers = await Promise.all(
      subjects.map(async (s) => ({
        s,
        mask: maskCanvas(await image(file('draft', i, s.id)), s.color),
      })),
    )
    if (v !== version || signal.aborted) return
    source = img
    masks = layers
    displayed = i
    draw()
  }
  for (const s of subjects) {
    $('s' + s.id).onclick = () => choose(s)
    $('s' + s.id).firstChild.style.backgroundColor = s.color
  }
  let mode = ''
  marking = marks({
    job,
    canvas: c,
    bar: $('markbar'),
    panel: $('markpanel'),
    idle: t('Выбрать героя', 'Кейіпкерді таңдау'),
    frame: () => displayed,
    view,
    redraw: draw,
    onmode: (value) => {
      mode = value
      warn()
    },
    apply: (points) =>
      submit(
        JSON.stringify({ points, subjects: selected }),
        '/points',
        'PUT',
      ),
    // The brush edits finished masks, so it needs a processed hero.
    brush: job.selected.length
      ? () => show('editor', view.subject, +$('frame').value - 1)
      : null,
  })
  c.addEventListener('click', (e) => {
    if (mode || displayed == null) return
    const [x, y] = point(e, c)
    const hit = masks.find(
      ({ mask }) => mask.getContext('2d').getImageData(x / scale, y / scale, 1, 1).data[3] > 60,
    )
    if (hit) choose(hit.s)
  })
  $('frame').oninput = () => load().catch(handle)
  $('next').onclick = () => show('style', view.subject, +$('frame').value - 1, selected)
  $('back').onclick = () => show('range')
  choose()
  load().catch(handle)
}

// A bounded, one-frame Kuwahara preview. Integral images keep radius changes cheap.
function filter(data, w, h) {
  const stride = w + 1
  const sums = Array.from(
    { length: 6 },
    () => new Float64Array(stride * (h + 1)),
  )
  for (let y = 1; y <= h; y++)
    for (let x = 1; x <= w; x++) {
      const i = ((y - 1) * w + x - 1) * 4,
        p = y * stride + x
      const a = data[i + 3] / 255,
        l = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]
      const values = [
        a,
        a * l,
        a * l * l,
        a * data[i],
        a * data[i + 1],
        a * data[i + 2],
      ]
      for (let k = 0; k < 6; k++) {
        const s = sums[k]
        s[p] = values[k] + s[p - 1] + s[p - stride] - s[p - stride - 1]
      }
    }
  return (r) => {
    const output = new Uint8ClampedArray(data)
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4
        if (!data[i + 3]) continue
        let best = Infinity
        for (const dx of [-r, 0])
          for (const dy of [-r, 0]) {
            const left = Math.max(0, x + dx),
              right = Math.min(w, x + dx + r + 1)
            const top = Math.max(0, y + dy) * stride,
              bottom = Math.min(h, y + dy + r + 1) * stride
            const sum = (s) =>
              s[bottom + right] -
              s[bottom + left] -
              s[top + right] +
              s[top + left]
            const a = sum(sums[0])
            if (a < 0.001) continue
            const variance = sum(sums[2]) / a - (sum(sums[1]) / a) ** 2
            if (variance >= best) continue
            best = variance
            for (let k = 0; k < 3; k++) output[i + k] = sum(sums[k + 3]) / a
          }
      }
    return output
  }
}
export function style({
  page,
  job,
  file,
  session,
  view,
  frame,
  show,
  submit,
  handle,
}) {
  const subjects = view.selection
  // Jobs made before the effects existed lack their keys.
  const { frames } = job.state,
    cfg = { ...effects, ...job.settings },
    presets = session.presets
  const controls = {
    dab: [t('Размер мазка', 'Жағынды өлшемі'), 1, 32, 1],
    contrast: [t('Контраст', 'Контраст'), 0, 4, 0.05],
    saturation: [t('Насыщенность', 'Қанықтық'), 0, 4, 0.05],
    edge: [t('Чёткость края', 'Жиек анықтығы'), 0, 4, 0.05],
  }
  const fine = {
    contrast: controls.contrast,
    saturation: controls.saturation,
    edge: controls.edge,
    steady: [t('Стабильность мазков', 'Жағындылардың тұрақтылығы'), 0, 1, 0.05],
    light: [t('Осветлить тёмного героя', 'Күңгірт кейіпкерді ашықтау'), 0, 1, 0.05],
    boil: [t('Дрожание линии', 'Сызықтың дірілі'), 0, 1, 0.05],
  }
  const lines = {
    outline: [t('Контур', 'Жиек сызығы'), 0, 1, 0.05],
    ornament: [t('Орнамент (қошқар мүйіз)', 'Ою-өрнек (қошқар мүйіз)'), 0, 1, 0.05],
  }
  const strength = [t('Сила фактуры', 'Фактура күші'), 0, 1, 0.05]
  const sliders = { dab: controls.dab, texture_amount: strength, ...lines, ...fine }
  const choices = {
    brush: [
      t('Кисть', 'Қылқалам'),
      {
        classic: t('Классика', 'Классикалық'),
        flow: t('По форме', 'Пішін бойымен'),
        strokes: t('Мазки кистью', 'Қылқалам жағындылары'),
        watercolor: t('Акварель', 'Акварель'),
      },
    ],
    texture: [
      t('Фактура', 'Фактура'),
      {
        none: t('Нет', 'Жоқ'),
        paper: t('Бумага', 'Қағаз'),
        canvas: t('Холст', 'Кенеп'),
        grain: t('Зерно', 'Түйіршік'),
        impasto: t('Густая краска', 'Қалың бояу'),
        felt: t('Войлок', 'Киіз'),
      },
    ],
    hold: [
      t('Кадры рисунка', 'Сурет кадрлары'),
      {
        1: t('Каждый кадр', 'Әр кадр сайын'),
        2: t('На двойки', 'Екі кадрда бір'),
        3: t('На тройки', 'Үш кадрда бір'),
      },
    ],
  }
  const choice = (k) =>
    `<label>${choices[k][0]}<select id="${k}">${options(choices[k][1], cfg[k])}</select></label>`
  const range = (k) => slide(k, ...sliders[k], cfg[k])
  const { points, pending: unsent } = stored(job)
  const pending = unsent && canTrack(job.state)
  const signal = page(
    3,
    t('Настройте стиль', 'Мәнерді баптаңыз'),
    `
    <div class="grid"><div class="panel sticky stack">
      <div class="stage checker"><canvas id="preview"></canvas></div>
      ${slide('frame', frameLabel, 1, frames.count, 1, frame + 1)}
      <p>${t('Предпросмотр одного кадра, уточняется после изменений. Цвета в анимации зависят от всего отрывка.', 'Бір кадрдың көрінісі, өзгерістен кейін нақтыланады. Анимациядағы түстер бүкіл үзіндіге байланысты.')}</p>
      ${button('back', t('Сменить героя', 'Кейіпкерді өзгерту'))}
    </div><div class="panel stack">
      <div class="presets">${Object.entries(presets)
        .map(
          ([k, v]) =>
            `<button id="${k}"><span class="swatches">${v.palette.map(() => '<i></i>').join('')}</span>${v[lang]}</button>`,
        )
        .join('')}</div>
      <div class="row" id="palette"></div>
      ${range('dab')}
      <h2>${t('Эффекты', 'Әсерлер')}</h2>
      ${choice('brush')}
      ${choice('texture')}
      <div id="strength">${range('texture_amount')}</div>
      ${Object.keys(lines).map(range).join('')}
      <details><summary>${t('Тонкая настройка', 'Нәзік баптау')}</summary>
        <div class="stack">${Object.keys(fine).map(range).join('')}${choice('hold')}</div>
      </details>
      <label>${t('Качество', 'Сапа')}<select id="quality">${options({ draft: t('Черновое', 'Нобай'), final: t('Высокое', 'Жоғары') }, cfg.quality)}</select></label>
      <label>${t('Движение', 'Қозғалыс')}<select id="mode">${options(modes, cfg.mode)}</select></label>
      ${pending ? `<p>${t('Отправим отметки на обработку.', 'Белгілерді өңдеуге жібереміз.')}</p>` : ''}
      ${button('render', t('Создать анимацию', 'Анимация жасау'), true)}
    </div></div>`,
  )
  const c = $('preview'),
    ctx = c.getContext('2d')
  c.style.setProperty(
    '--display-width',
    (56 * frames.width) / frames.height + 'vh',
  )
  let run,
    filtered,
    last,
    width,
    height,
    serial = 0,
    wanted = 0,
    timer,
    request
  // The server paints the frame exactly, once the controls rest.
  function cancel() {
    wanted++
    clearTimeout(timer)
    request?.abort()
  }
  function refresh() {
    cancel()
    const v = wanted
    timer = setTimeout(() => accurate(v), 250)
  }
  async function accurate(v, attempt = 1) {
    if (signal.aborted || v !== wanted) return
    request = new AbortController()
    try {
      const response = await fetch('/api/jobs/' + job.id + '/look', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRF-Token': session.csrf,
        },
        body: JSON.stringify({
          settings: look(),
          subjects,
          frame: +$('frame').value - 1,
        }),
        signal: request.signal,
      })
      if (v !== wanted) return
      // Another preview is still being painted.
      if (response.status === 429 && attempt < 8) {
        timer = setTimeout(
          () => accurate(v, attempt + 1),
          Math.min(1500, 300 * attempt),
        )
        return
      }
      if (!response.ok) return paint()
      const picture = await createImageBitmap(await response.blob())
      if (signal.aborted || v !== wanted) return
      c.width = picture.width
      c.height = picture.height
      ctx.drawImage(picture, 0, 0)
    } catch {
      // The quick approximation stays: a preview is never worth an error.
      if (v === wanted) paint()
    }
  }
  signal.addEventListener('abort', cancel)
  const look = () => ({
    style: cfg.style,
    palette: cfg.palette,
    dab: cfg.dab,
    contrast: cfg.contrast,
    saturation: cfg.saturation,
    edge: cfg.edge,
    ...Object.fromEntries(Object.keys(effects).map((k) => [k, cfg[k]])),
  })
  async function load() {
    cancel()
    const v = ++serial,
      i = +$('frame').value - 1
    $('frameOut').value = i + 1
    const [img, ...masks] = await Promise.all([
      image(file('frames', i)),
      ...subjects.map((id) => image(file('draft', i, id))),
    ])
    if (signal.aborted || v !== serial) return
    const scale = Math.min(1, 640 / Math.max(img.width, img.height))
    c.width = Math.round(img.width * scale)
    c.height = Math.round(img.height * scale)
    ctx.drawImage(img, 0, 0, c.width, c.height)
    ctx.globalCompositeOperation = 'destination-in'
    const union = canvas(c.width, c.height)
    for (const mask of masks)
      union.getContext('2d').drawImage(maskCanvas(mask, 'white'), 0, 0, c.width, c.height)
    ctx.drawImage(union, 0, 0)
    ctx.globalCompositeOperation = 'source-over'
    width = c.width
    height = c.height
    run = filter(ctx.getImageData(0, 0, width, height).data, width, height)
    last = null
    paint()
    refresh()
  }
  function paint() {
    if (!run || signal.aborted) return
    if (last !== cfg.dab) {
      filtered = run(
        Math.max(1, Math.round((cfg.dab * width) / frames.width)),
      )
      last = cfg.dab
    }
    const colors = (cfg.palette || presets[cfg.style].palette).map((v) =>
      v
        .slice(1)
        .match(/../g)
        .map((n) => parseInt(n, 16)),
    )
    const strength = cfg.palette
      ? 1
      : { steppe: 0.36, gold: 0.78, night: 0.89, poster: 0.94, ink: 1 }[
          cfg.style
        ]
    const out = new ImageData(new Uint8ClampedArray(filtered), width, height),
      data = out.data
    for (let i = 0; i < data.length; i += 4) {
      if (!data[i + 3]) continue
      const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]
      const x = Math.max(0, Math.min(1, (lum / 255 - 0.5) * cfg.contrast + 0.5))
      let step = x * (colors.length - 1)
      if (cfg.style === 'poster') step = Math.round(step * 2) / 2
      const j = Math.min(colors.length - 2, Math.floor(step))
      for (let k = 0; k < 3; k++) {
        const tint =
          colors[j][k] + (colors[j + 1][k] - colors[j][k]) * (step - j)
        data[i + k] =
          strength * tint +
          (1 - strength) * (x * 255 + (data[i + k] - lum) * 1.25)
      }
      const l = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]
      for (let k = 0; k < 3; k++)
        data[i + k] = l + (data[i + k] - l) * cfg.saturation
      data[i + 3] = (data[i + 3] - 128) * (0.95 + 0.7 * cfg.edge) + 128
    }
    c.width = width
    c.height = height
    ctx.putImageData(out, 0, 0)
  }
  function palette() {
    for (const k in presets) $(k).setAttribute('aria-pressed', k === cfg.style)
    const colors = cfg.palette || presets[cfg.style].palette
    $('palette').innerHTML = colors
      .map(
        (v, i) =>
          `<input type="color" aria-label="${t('Цвет', 'Түс')} ${i + 1}" value="${v}">`,
      )
      .join('')
    $('palette').oninput = () => {
      cfg.palette = Array.from($('palette').children, (v) => v.value)
      paint()
      refresh()
    }
    paint()
    refresh()
  }
  function sync() {
    for (const k in effects) {
      $(k).value = cfg[k]
      if (k in sliders) $(k + 'Out').value = cfg[k]
    }
    $('strength').hidden = cfg.texture === 'none'
  }
  for (const k in presets) {
    $(k)
      .querySelectorAll('i')
      .forEach((el, i) => (el.style.backgroundColor = presets[k].palette[i]))
    $(k).onclick = () => {
      cfg.style = k
      cfg.palette = null
      for (const key in effects) cfg[key] = presets[k].look?.[key] ?? cfg[key]
      sync()
      palette()
    }
  }
  for (const k in sliders)
    $(k).oninput = () => {
      cfg[k] = +$(k).value
      $(k + 'Out').value = cfg[k]
      // The approximation knows nothing of the effects: leave the picture.
      if (k in controls) requestAnimationFrame(paint)
      refresh()
    }
  for (const k in choices)
    $(k).oninput = () => {
      cfg[k] = k === 'hold' ? +$(k).value : $(k).value
      sync()
      refresh()
    }
  $('frame').oninput = () => load().catch(handle)
  $('back').onclick = () => show('pick', view.subject, 0, subjects)
  $('render').onclick = () => {
    const quality = $('quality').value
    const settings = { ...look(), mode: $('mode').value }
    const repaint = quality === cfg.quality &&
      job.selected.length === subjects.length &&
      subjects.every((id, i) => job.selected[i] === id)
    if (!repaint) Object.assign(settings, { quality, loop_choice: 0 })
    if (pending)
      submit(
        JSON.stringify({ points, subjects, settings }),
        '/points',
        'PUT',
      )
    else
      submit({
        op: repaint ? 'repaint' : 'finish',
        subjects,
        settings,
      })
  }
  sync()
  palette()
  load().catch(handle)
}
// The effects and their values for jobs and presets that do not name them.
const effects = {
  brush: 'classic',
  texture: 'none',
  texture_amount: 0.5,
  outline: 0,
  ornament: 0,
  steady: 0,
  boil: 0,
  light: 0,
  hold: 1,
}
export const modes = {
  loop: t('Лучший цикл', 'Үздік цикл'),
  range: t('Весь отрывок', 'Бүкіл үзінді'),
  pingpong: t('Туда и обратно', 'Алға және артқа'),
}
