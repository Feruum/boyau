import {
  $,
  t,
  button,
  slide,
  options,
  image,
  point,
  canvas,
  maskCanvas,
  esc,
  bytes,
} from './common.js'
import { modes } from './style.js'
import { marks, sharp } from './marks.js'

const reasons = {
  empty: t('Пустая маска', 'Бос бетперде'),
  frame_edge: t('Край кадра', 'Кадр жиегі'),
  crop_edge: t('Обрезан край', 'Жиек кесілген'),
  scraps: t('Лишние детали', 'Артық бөліктер'),
  holes: t('Пробелы', 'Бос орындар'),
  area_jump: t('Скачок площади', 'Аудан өзгерді'),
  contour_jump: t('Скачок контура', 'Контур өзгерді'),
  disagreement: t('Контур под вопросом', 'Контур күмәнді'),
  lost_detail: t('Пропали детали', 'Бөлшектер жоғалды'),
  part_lost: t('Пропала часть героя', 'Кейіпкердің бір бөлігі жоғалды'),
  background_between: t(
    'Остался фон внутри контура',
    'Контур ішінде фон қалып қойды',
  ),
  collapse: t('Маска развалилась', 'Бетперде бұзылып кетті'),
  cut_by_frame: t(
    'Герой обрезан краем видео',
    'Кейіпкер бейне жиегімен қиылған',
  ),
}
function review(flagged, many) {
  if (!flagged.length)
    return `<p>${t('Подозрительных кадров нет.', 'Күмәнді кадрлар жоқ.')}</p>`
  const groups = new Map()
  flagged.forEach((check, i) => {
    for (const key of new Set(check.reasons)) {
      if (!groups.has(key)) groups.set(key, [])
      groups.get(key).push(i)
    }
  })
  const edge = groups.get('cut_by_frame')
  groups.delete('cut_by_frame')
  const priority = ['part_lost', 'background_between', 'holes', 'scraps', 'lost_detail', 'empty', 'collapse']
  const rank = (key) => priority.includes(key) ? priority.indexOf(key) : priority.length
  const rows = [...groups.keys()].sort((a, b) => rank(a) - rank(b)).map((key) => {
    const items = groups.get(key)
    const mode = ['background_between', 'scraps'].includes(key) ? 'no' : 'yes'
    const buttons = items.map((i) => {
      const { frame, subject } = flagged[i]
      const label = many ? t('Герой ', 'Кейіпкер ') + subject + ' · ' : ''
      return `<button data-check="${i}" data-mode="${mode}">${label}№ ${frame + 1}</button>`
    })
    return `<details><summary>${reasons[key] || t('Контур', 'Контур')} · ${items.length}</summary>
      <div class="row">${buttons.join('')}</div></details>`
  })
  if (edge) {
    const frames = [...new Set(edge.map((i) => flagged[i].frame + 1))].sort((a, b) => a - b)
    const ranges = []
    for (const n of frames) {
      const last = ranges.at(-1)
      if (last && last[1] === n - 1) last[1] = n
      else ranges.push([n, n])
    }
    const numbers = ranges.map(([a, b]) => a === b ? a : a + '–' + b)
    rows.push(`<p>${reasons.cut_by_frame} · № ${numbers.join(', ')}</p>`)
  }
  return rows.join('')
}

// What a file is for, the most useful first. The file name is secondary.
const downloads = [
  [
    t('Видео', 'Бейне'),
    [
      ['video.mp4', t('Видео с фоном', 'Аясы бар бейне')],
      [
        'animation.webm',
        t('Видео с прозрачным фоном', 'Аясы мөлдір бейне'),
      ],
      [
        'preview.webp',
        t('Маленькая анимация для отправки', 'Жіберуге арналған шағын анимация'),
      ],
      [
        'demo.html',
        t('Плеер, открывается без интернета', 'Интернетсіз ашылатын ойнатқыш'),
      ],
    ],
  ],
  [
    t('Для сайта', 'Сайтқа'),
    [
      [
        /^desktop-\d+\.webp$/,
        t('Кадры для компьютера', 'Компьютерге арналған кадрлар'),
      ],
      [
        'desktop.json',
        t('Разметка кадров для компьютера', 'Компьютер кадрларының белгіленуі'),
      ],
      [
        /^mobile-\d+\.webp$/,
        t('Кадры для телефона', 'Телефонға арналған кадрлар'),
      ],
      [
        'mobile.json',
        t('Разметка кадров для телефона', 'Телефон кадрларының белгіленуі'),
      ],
    ],
  ],
  [
    t('Для монтажа', 'Монтажға'),
    [
      [
        'frames.zip',
        t('Все кадры PNG с прозрачностью', 'Барлық мөлдір PNG кадрлар'),
      ],
    ],
  ],
]
function links(files, file) {
  const rest = new Set(files.keys())
  const link = (i, label) => {
    rest.delete(i)
    const { name, bytes: size } = files[i]
    return `<a href="${file('export', i)}" download><span>${esc(label)}<small>${esc(name)} · ${bytes(size)}</small></span><b aria-hidden="true">↓</b></a>`
  }
  const group = (title, items) =>
    items.length ? `<h3>${title}</h3>${items.join('')}` : ''
  const html = downloads.map(([title, kinds]) =>
    group(
      title,
      kinds.flatMap(([match, label]) =>
        [...rest]
          .filter((i) =>
            typeof match === 'string'
              ? files[i].name === match
              : match.test(files[i].name),
          )
          // A large clip is split into several atlas sheets.
          .map((i, n, all) =>
            link(i, all.length > 1 ? `${label}, ${n + 1}` : label),
          ),
      ),
    ),
  )
  html.push(
    group(
      t('Другое', 'Басқа'),
      [...rest].map((i) => link(i, files[i].name)),
    ),
  )
  return html.join('')
}
export function result({
  page,
  job,
  file,
  show,
  submit,
  uploadAsset,
  view,
  frame,
  handle,
}) {
  const { exports: files, frames, loops, checks } = job.state
  const { selected } = job
  const { aspect, repeat = 1, sound = 'none', background: saved } = job.settings
  const movieView = job.settings.herd > 1 || (saved && (aspect || repeat > 1 || sound !== 'none'))
  const flagged = checks.filter((v) => v.flagged)
  const choice = job.settings.loop_choice,
    mode = job.settings.mode
  const cycle = mode === 'loop' && loops[choice]
  const sequence = Array.from({ length: frames.count }, (_, i) => i).slice(
    cycle ? cycle.start : 0,
    cycle ? cycle.end : frames.count,
  )
  if (mode === 'pingpong') sequence.push(...sequence.slice(1, -1).reverse())
  // Animating on twos or threes holds the picture, as the exported files do.
  const hold = job.settings.hold || 1
  const held = (j) => j - (j % hold)
  const order = sequence.map((_, j) => sequence[held(j)])
  // A held-out frame has no picture of its own: go to the entry that covers it.
  const entryOf = (n) => Math.max(0, sequence.indexOf(n))
  const signal = page(
    4,
    t('Анимация готова', 'Анимация дайын'),
    `
  <div class="grid">
    <div class="stack">
      <div class="panel stack">
        <div class="stack" id="markbar"></div>
        <div class="stack" id="marking" hidden>
          <div class="stage"><canvas id="mcanvas" aria-label="${t('Кадр', 'Кадр')}" width="${frames.width}" height="${frames.height}"></canvas></div>
          ${slide('mframe', t('Кадр', 'Кадр'), 1, frames.count, 1, 1)}
        </div>
        <div class="stack" id="viewer">
        <div class="stage checker" id="background">
          ${movieView ? '<video id="herdVideo" muted playsinline loop controls></video>' : ''}
          <div id="surface" ${movieView ? 'hidden' : ''}>
            <canvas id="after"></canvas><canvas id="compare"></canvas><i id="divider"></i>
          </div>
        </div>
        <div class="player" ${movieView ? "hidden" : ""}>
          ${button('toggle', t('Пуск', 'Ойнату'))}
          <input id="seek" aria-label="${t('Позиция', 'Орны')}" type="range" min="0" max="${order.length - 1}" value="0">
          <output id="num"></output>
          <select id="speed" aria-label="${t('Скорость', 'Жылдамдық')}">${options({ '.25': '0.25×', '.5': '0.5×', 1: '1×', 1.5: '1.5×', 2: '2×' }, 1)}</select>
        </div>
        <label ${movieView ? "hidden" : ""}><span class="between">${t('До', 'Дейін')}<span>${t('Сравнить', 'Салыстыру')}</span>${t('После', 'Кейін')}</span>
          <input id="split" type="range" min="0" max="100" value="100" aria-label="${t('Сравнение', 'Салыстыру')}"></label>
        ${button('restyle', t('Изменить стиль', 'Мәнерді өзгерту'))}
        <section class="stack" id="scene">
          <div class="row">
            <h2>${t('Фон', 'Ая')}</h2>
            <select id="bg" aria-label="${t('Фон', 'Ая')}">${options({ grid: t('Без фона', 'Аясыз'), custom: t('Цвет', 'Түс'), photo: t('Своё фото', 'Өз фотом') }, 'grid')}</select>
            <input type="color" id="custom" value="#dfd4c0" aria-label="${t('Цвет фона', 'Ая түсі')}">
          </div>
          <div class="stack" id="photoOptions">
            <small>JPEG, PNG, WebP · 12 МБ · 40 Мп</small>
            <div class="row">
              ${button('choosePhoto', t('Выбрать фото', 'Фото таңдау'))}
              <input type="file" id="photo" accept="image/jpeg,image/png,image/webp" hidden>
              <small id="photoName"></small>
            </div>
            <label class="row"><input type="checkbox" id="paintPhoto">${t('Нарисовать фото кистью', 'Фотоны қылқаламмен салу')}</label>
          </div>
          <div id="shading">${slide('shadow', t('Тень', 'Көлеңке'), 0, 1, 0.05, job.settings.shadow ?? 0)}</div>
          <h2>${t('Стадо', 'Табын')}</h2>
          ${slide('herd', t('Число героев', 'Кейіпкерлер саны'), 1, 12, 1, job.settings.herd ?? 1)}
          ${slide('herd_spread', t('Расстояние', 'Арақашықтық'), 0, 1, 0.01, job.settings.herd_spread ?? 0.5)}
          <div class="stack" id="movieOptions">
            <div class="movieRow">
              <label>${t('Формат', 'Пішім')}
                <select id="aspect">${options({ '': t('Исходный', 'Бастапқы'), '9:16': '9:16', '1:1': '1:1', '16:9': '16:9' }, aspect || '')}</select>
              </label>
              <label>${t('Звук', 'Дыбыс')}
                <select id="sound">${options({ none: t('Без звука', 'Дыбыссыз'), source: t('Из видео', 'Бейнеден'), file: t('Свой файл', 'Өз файлым') }, sound)}</select>
              </label>
            </div>
            <div class="row" id="soundOptions">
              ${button('chooseSound', t('Выбрать аудио', 'Аудио таңдау'))}
              <input type="file" hidden id="audioFile" accept=".mp3,.m4a,.aac,.wav,.ogg,.opus,.flac">
              <small id="audioName"></small><small>20 МБ · 10 мин</small>
            </div>
            ${slide('repeat', t('Повторы', 'Қайталау') + ' · ≤60 с', 1, 20, 1, repeat)}
            ${job.state.warnings?.includes('no_audio') ? `<small>${t('В видео нет звука. Ролик сохранён без звука.', 'Бейнеде дыбыс жоқ. Бейне дыбыссыз сақталды.')}</small>` : ''}
          </div>
          ${button('applyBg', t('Применить', 'Қолдану'))}
        </section>
        </div>
      </div>
      <div class="panel stack" id="markpanel"></div>
      <div class="panel stack">
        <div class="between"><h2>${t('Проверка кадров', 'Кадрларды тексеру')}</h2>${button('edit', t('Исправить маску', 'Бетпердені түзету'))}</div>
        ${review(flagged, selected.length > 1)}
      </div>
    </div>
    <div class="stack">
      <div class="panel stack">
        <h2>${t('Движение', 'Қозғалыс')}</h2>
        ${!loops.length ? `<p>${t('Хорошего цикла нет. Можно использовать весь отрывок или движение туда и обратно.', 'Жақсы цикл табылмады. Бүкіл үзіндіні немесе алға және артқа қозғалысты таңдаңыз.')}</p>` : ''}
        <select id="loop" aria-label="${t('Цикл и оценка', 'Цикл және бағасы')}">
          ${options({ ...Object.fromEntries(loops.map((v, i) => [i, `${t('Цикл', 'Цикл')} ${v.start + 1}–${v.end} · ${Math.round(v.score * 100)}%`])), range: modes.range, pingpong: modes.pingpong }, cycle ? choice : mode === 'loop' ? 'range' : mode)}
        </select>
        ${button('apply', t('Применить', 'Қолдану'))}
      </div>
      <div class="panel stack links"><h2>${t('Скачать', 'Жүктеп алу')}</h2>
        ${links(files, file)}
      </div>
    </div>
  </div>`,
  )
  const after = $('after'),
    before = $('compare'),
    seek = $('seek'),
    toggle = $('toggle')
  const bg = $('bg'), custom = $('custom'), photo = $('photo'),
    shadow = $('shadow'), apply = $('applyBg'), surface = $('surface')
  const video = $('herdVideo')
  const audio = $('audioFile')
  $('sound').onchange = scene
  $('chooseSound').onclick = () => audio.click()
  audio.onchange = () => {
    if (audio.files[0]?.size > 20 * 1024 ** 2) {
      audio.value = ''
      handle(new Error('sound'))
    }
    $('audioName').textContent = audio.files[0]?.name || ''
    scene()
  }
  for (const id of ['herd', 'herd_spread', 'repeat'])
    $(id).oninput = () => ($(id + 'Out').value = $(id).value)
  bg.value = saved === 'photo' ? 'photo' : saved ? 'custom' : 'grid'
  if (bg.value === 'custom') custom.value = saved
  $('paintPhoto').checked = job.settings.background_paint ?? true
  let local
  function scene() {
    const transparent = bg.value === 'grid', own = bg.value === 'photo'
    custom.hidden = bg.value !== 'custom'
    $('photoOptions').hidden = !own
    $('shading').hidden = transparent
    $('movieOptions').hidden = transparent
    const ownSound = !transparent && $('sound').value === 'file'
    $('soundOptions').hidden = !ownSound
    apply.disabled = (own && !local && saved !== 'photo') ||
      (ownSound && !audio.files.length && sound !== 'file')
    $('background').classList.toggle('checker', transparent)
    const src = local || (saved === 'photo' && file('backdrop'))
    surface.style.background = own && src ? `url("${src}") center / cover` :
      bg.value === 'custom' ? custom.value : ''
  }
  custom.oninput = scene
  bg.onchange = () => {
    scene()
    draw().catch(handle)
  }
  $('choosePhoto').onclick = () => photo.click()
  photo.onchange = () => {
    if (local) URL.revokeObjectURL(local)
    local = undefined
    const blob = photo.files[0]
    if (blob?.size > 12 * 1024 ** 2) {
      photo.value = ''
      handle(new Error('background'))
    } else if (blob) local = URL.createObjectURL(blob)
    $('photoName').textContent = local ? blob.name : ''
    scene()
  }
  signal.addEventListener('abort', () => { if (local) URL.revokeObjectURL(local) })
  shadow.oninput = () => {
    $('shadowOut').value = shadow.value
    draw().catch(handle)
  }
  apply.onclick = async () => {
    const background = bg.value === 'custom' ? custom.value : bg.value === 'photo' ? 'photo' : null
    const settings = { background, background_paint: $('paintPhoto').checked, shadow: +shadow.value,
      aspect: background && ($('aspect').value || null),
      repeat: background ? +$('repeat').value : 1,
      sound: background ? $('sound').value : 'none',
      herd: +$('herd').value, herd_spread: +$('herd_spread').value }
    pause()
    apply.disabled = true
    try {
      if (background === 'photo' && local) await uploadAsset('background', photo.files[0])
      if (!signal.aborted && background && settings.sound === 'file' && audio.files[0])
        await uploadAsset('sound', audio.files[0])
      if (!signal.aborted) await submit({ op: 'repaint', settings })
    } catch (e) {
      handle(e)
    } finally {
      if (!signal.aborted) scene()
    }
  }
  scene()
  function split() {
    const pos = +$('split').value
    $('split').setAttribute('aria-valuetext',
      t('До', 'Дейін') + ' ' + (100 - pos) + '%, ' + t('После', 'Кейін') + ' ' + pos + '%',
    )
    before.style.clipPath = `inset(0 0 0 ${pos}%)`
    $('divider').style.left = pos + '%'
    $('divider').hidden = pos === 0 || pos === 100
  }
  $('split').oninput = split
  split()
  let playing =
    !matchMedia('(prefers-reduced-motion: reduce)').matches && order.length > 1
  let index = entryOf(frame),
    timer,
    version = 0,
    metadata
  const offsets = new Map()
  const images = new Map()
  function cached(src) {
    if (!images.has(src)) {
      if (images.size >= 10) images.delete(images.keys().next().value)
      images.set(src, image(src))
    }
    return images.get(src)
  }
  function pause() {
    video?.pause()
    playing = false
    toggle.textContent = t('Пуск', 'Ойнату')
    clearTimeout(timer)
  }
  // Preview the compressed strip of alpha under the feet at display scale.
  const footprints = new Map()
  function shade(ctx, at) {
    if (!+shadow.value || bg.value === 'grid') return
    const w = after.width, h = after.height
    if (!footprints.has(at)) {
      const pixels = ctx.getImageData(0, 0, w, h).data
      let top = 0, bottom = w * h
      while (top < bottom && !pixels[top * 4 + 3]) top++
      while (bottom > top && !pixels[bottom * 4 - 1]) bottom--
      footprints.set(at, [Math.floor(top / w), Math.ceil(bottom / w)])
    }
    const [top, bottom] = footprints.get(at)
    if (bottom <= top || bottom === h) return
    const depth = Math.max(2, Math.floor((bottom - top) / 10))
    const strip = Math.max(1, Math.floor(depth / 3))
    ctx.save()
    ctx.globalCompositeOperation = 'destination-over'
    ctx.globalAlpha = 0.55 * shadow.value
    ctx.filter = `brightness(0) blur(${depth / 6}px)`
    ctx.drawImage(after, 0, bottom - depth, w, depth, 0, bottom - strip / 2, w, strip)
    ctx.restore()
  }
  async function draw() {
    if (video) return
    const v = ++version,
      at = held(index),
      i = order[index],
      start = performance.now()
    clearTimeout(timer)
    const [orig, ...layers] = await Promise.all([
      cached(file('frames', i)),
      ...selected.map((id) => cached(file('painted', i, id))),
    ])
    if (signal.aborted || version !== v) return
    let dx = 0,
      dy = 0
    const ctx = after.getContext('2d', { willReadFrequently: true })
    ctx.clearRect(0, 0, after.width, after.height)
    // Every layer shares the loop translation. Undo the crop of a visible sprite.
    const entry = metadata?.sprites.find(
      (s) => s.frame === at && selected.includes(s.subject),
    )
    if (entry && !offsets.has(at)) {
      const paint = layers[selected.indexOf(entry.subject)]
      ctx.drawImage(paint, 0, 0)
      const pixels = ctx.getImageData(0, 0, paint.width, paint.height).data
      let x = paint.width,
        y = paint.height
      for (let p = 3; p < pixels.length; p += 4)
        if (pixels[p]) {
          x = Math.min(x, (p >> 2) % paint.width)
          y = Math.min(y, Math.floor((p >> 2) / paint.width))
        }
      offsets.set(at, [entry.offset[0] - x, entry.offset[1] - y])
    }
    if (entry) {
      ;[dx, dy] = offsets.get(at)
      ctx.clearRect(0, 0, after.width, after.height)
    }
    for (const paint of layers) ctx.drawImage(paint, dx, dy)
    shade(ctx, at)
    const original = before.getContext('2d')
    original.clearRect(0, 0, before.width, before.height)
    original.drawImage(orig, dx, dy)
    seek.value = index
    $('num').value = index + 1 + ' / ' + order.length
    toggle.textContent = playing ? t('Пауза', 'Кідірту') : t('Пуск', 'Ойнату')
    if (playing)
      timer = setTimeout(
        () => {
          index = (index + 1) % order.length
          draw().catch(handle)
        },
        Math.max(
          0,
          1000 / frames.fps / +$('speed').value - (performance.now() - start),
        ),
      )
  }
  async function init() {
    if (video) {
      const movie = files.findIndex((f) => f.name === (saved ? 'video.mp4' : 'animation.webm'))
      video.muted = true
      video.autoplay = playing
      video.ontimeupdate = () => {
        index = Math.floor(video.currentTime * frames.fps) % order.length
      }
      video.src = file('playback', movie)
      signal.addEventListener('abort', () => video.pause())
      return
    }
    const info = files.findIndex((f) => f.name === 'desktop.json')
    if (cycle && info >= 0)
      metadata = await (await fetch(file('export', info))).json()
    if (signal.aborted) return
    after.width = before.width = metadata?.width || frames.width
    after.height = before.height = metadata?.height || frames.height
    $('surface').style.setProperty(
      '--display-width',
      (56 * after.width) / after.height + 'vh',
    )
    await draw()
  }
  signal.addEventListener('abort', () => clearTimeout(timer))

  // Marking shows the source frame with the current mask over it.
  const board = $('mcanvas'),
    pen = board.getContext('2d'),
    scale = sharp(frames.width)
  board.width = frames.width * scale
  board.height = frames.height * scale
  pen.scale(scale, scale)
  const marked = () => +$('mframe').value - 1
  board.style.setProperty(
    '--display-width',
    (56 * frames.width) / frames.height + 'vh',
  )
  let layer,
    displayed,
    loaded = 0,
    open = false,
    wanted // frame of the flagged check being opened
  function redraw() {
    if (!layer) return
    pen.drawImage(layer[0], 0, 0)
    pen.globalAlpha = 0.45
    pen.drawImage(layer[1], 0, 0)
    pen.globalAlpha = 1
    marking.paint(pen)
  }
  async function load() {
    displayed = null
    const v = ++loaded,
      i = marked()
    $('mframeOut').value = i + 1
    const subject = view.subject
    const colour = job.state.subjects.find((s) => s.id === subject)?.color
    const [photo, mask] = await Promise.all([
      image(file('frames', i)),
      image(file('mask', i, subject)),
    ])
    if (signal.aborted || v !== loaded) return
    layer = [photo, maskCanvas(mask, colour || '#3055ff')]
    displayed = i
    redraw()
  }
  function showMarks(value) {
    if (value) {
      // A flagged frame may lie outside the loop that is playing.
      const at = wanted ?? (open ? marked() : order[index])
      $('mframe').value = at + 1
      wanted = undefined
      pause()
      $('viewer').hidden = true
      $('marking').hidden = false
      open = true
      load().catch(handle)
    } else if (open) {
      open = false
      $('viewer').hidden = false
      $('marking').hidden = true
      index = entryOf(marked())
      draw().catch(handle)
    }
  }
  const marking = marks({
    job,
    canvas: board,
    bar: $('markbar'),
    panel: $('markpanel'),
    idle: t('Смотреть', 'Көру'),
    frame: () => displayed,
    view,
    onsubject: () => {
      if (open) load().catch(handle)
    },
    redraw,
    onmode: showMarks,
    apply: (points) =>
      submit(
        JSON.stringify({ points, subjects: selected }),
        '/points',
        'PUT',
      ),
    brush: () => show('editor', view.subject, open ? marked() : order[index]),
  })
  $('mframe').oninput = () => load().catch(handle)
  toggle.onclick = () => {
    if (playing) pause()
    else {
      playing = true
      draw().catch(handle)
    }
  }
  seek.oninput = () => {
    pause()
    index = +seek.value
    draw().catch(handle)
  }
  $('restyle').onclick = () => show('style', view.subject, order[index])
  $('edit').onclick = () => show('editor', view.subject, open ? marked() : order[index])
  for (const el of document.querySelectorAll('[data-check]')) {
    el.onclick = () => {
      const v = flagged[+el.dataset.check]
      if (marking.none) return show('editor', v.subject, v.frame)
      view.subject = v.subject
      marking.update()
      wanted = v.frame
      marking.setMode(el.dataset.mode)
      board.focus({ preventScroll: true })
      $('markbar').scrollIntoView({ block: 'start' })
    }
  }
  $('apply').onclick = () => {
    const value = $('loop').value
    submit({
      op: 'repaint',
      settings: {
        mode: isNaN(+value) ? value : 'loop',
        loop_choice: +value || 0,
      },
    })
  }
  init().catch(handle)
}

export function editor({
  page,
  job,
  file,
  subject,
  frame,
  show,
  submit,
  handle,
}) {
  const { width: w, height: h, count } = job.state.frames
  const signal = page(
    4,
    t('Правка маски', 'Бетпердені түзету'),
    `
    <div class="grid"><div class="panel stack">
      <div class="viewport"><canvas id="mask" tabindex="0" aria-label="${t('Маска', 'Бетперде')}" width="${w}" height="${h}"></canvas></div>
      <div class="between">${button('prev', t('Назад', 'Артқа'))}<output>${frame + 1} / ${count}</output>${button('next', t('Вперёд', 'Алға'))}</div>
      <p>${t('Стрелки перемещают кисть, Shift ускоряет, пробел рисует.', 'Көрсеткілер қылқаламды жылжытады, Shift жылдамдатады, бос орын сызады.')}</p>
    </div><div class="panel stack">
      <div class="row">${button('brush', t('Кисть', 'Қылқалам'))}${button('erase', t('Ластик', 'Өшіргіш'))}${button('undo', t('Отменить штрих', 'Сызықты қайтару'))}</div>
      ${slide('size', t('Размер, px', 'Өлшемі, px'), 1, Math.min(150, w), 1, 20)}
      ${slide('zoom', t('Масштаб, %', 'Масштаб, %'), 50, 400, 10, 100)}
      ${button('save', t('Сохранить и перерисовать', 'Сақтау және қайта бояу'), true)}
      ${button('leave', t('К результату', 'Нәтижеге өту'))}
    </div></div>`,
  )
  const c = $('mask'),
    ctx = c.getContext('2d'),
    mask = canvas(w, h),
    m = mask.getContext('2d', { willReadFrequently: true })
  let photo,
    painting = false,
    erase = false,
    last,
    cursor = [w / 2, h / 2]
  const history = []
  function redraw() {
    if (!photo) return
    ctx.drawImage(photo, 0, 0)
    ctx.globalAlpha = 0.55
    ctx.drawImage(mask, 0, 0)
    ctx.globalAlpha = 1
    ctx.beginPath()
    ctx.arc(...cursor, +$('size').value / 2, 0, Math.PI * 2)
    ctx.lineWidth = 3
    ctx.strokeStyle = 'black'
    ctx.stroke()
    ctx.lineWidth = 1
    ctx.strokeStyle = 'white'
    ctx.stroke()
    $('undo').disabled = $('save').disabled = !history.length
  }
  function tool(value) {
    erase = value
    $('brush').setAttribute('aria-pressed', !value)
    $('erase').setAttribute('aria-pressed', value)
  }
  $('brush').onclick = () => tool(false)
  $('erase').onclick = () => tool(true)
  tool(false)
  function start() {
    if (history.length >= 12) history.shift()
    history.push(m.getImageData(0, 0, w, h))
    last = cursor
  }
  function stroke() {
    m.globalCompositeOperation = erase ? 'destination-out' : 'source-over'
    m.lineWidth = +$('size').value
    m.lineCap = 'round'
    m.strokeStyle = '#3055ff'
    m.beginPath()
    m.moveTo(...last)
    m.lineTo(...cursor)
    m.stroke()
    last = cursor
    redraw()
  }
  c.onpointerdown = (e) => {
    if (!photo) return
    c.setPointerCapture(e.pointerId)
    cursor = point(e, c)
    painting = true
    start()
    stroke()
  }
  c.onpointermove = (e) => {
    cursor = point(e, c)
    if (painting) stroke()
    else redraw()
  }
  c.onlostpointercapture = () => (painting = false)
  c.onkeydown = (e) => {
    if (!photo) return
    const delta = e.shiftKey ? 10 : 1
    if (e.key === ' ') {
      e.preventDefault()
      start()
      stroke()
      return
    }
    const move = {
      ArrowLeft: [-delta, 0],
      ArrowRight: [delta, 0],
      ArrowUp: [0, -delta],
      ArrowDown: [0, delta],
    }[e.key]
    if (!move) return
    e.preventDefault()
    cursor = cursor.map((v, i) =>
      Math.max(0, Math.min([w, h][i] - 1, v + move[i])),
    )
    redraw()
  }
  $('size').oninput = () => {
    $('sizeOut').value = $('size').value
    redraw()
  }
  $('zoom').oninput = () => {
    $('zoomOut').value = $('zoom').value
    c.style.width = $('zoom').value + '%'
  }
  $('zoom').oninput()
  $('undo').onclick = () => {
    m.putImageData(history.pop(), 0, 0)
    redraw()
  }
  function leave(i) {
    if (
      history.length &&
      !confirm(t('Отменить изменения?', 'Өзгерістерді алып тастау керек пе?'))
    )
      return
    show(i === null ? 'result' : 'editor', subject, i ?? frame)
  }
  $('prev').disabled = !frame
  $('next').disabled = frame === count - 1
  $('prev').onclick = () => leave(frame - 1)
  $('next').onclick = () => leave(frame + 1)
  $('leave').onclick = () => leave(null)
  $('save').disabled = $('undo').disabled = true
  $('save').onclick = () => {
    const data = m.getImageData(0, 0, w, h).data,
      gray = new Uint8Array(w * h)
    for (let i = 0; i < gray.length; i++) gray[i] = data[i * 4 + 3]
    submit(gray, '/mask/' + subject + '/' + frame, 'PUT')
  }
  Promise.all([
    image(file('frames', frame)),
    image(file('mask', frame, subject)),
  ])
    .then(([img, layer]) => {
      if (signal.aborted) return
      photo = img
      m.drawImage(maskCanvas(layer, '#3055ff'), 0, 0)
      redraw()
    })
    .catch(handle)
}
