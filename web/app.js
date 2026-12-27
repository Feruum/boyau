import { $, lang, t, bytes, button, options, warn, errors } from './common.js'
import { pick, style } from './style.js'
import { result, editor } from './result.js'

let session, job, controller, poll, expiry
let id = localStorage.job
let currentView
// Only restore controls from this tab, and only for the same completed revision.
window.addEventListener('pagehide', () => {
  if (!currentView || !job || $('progress')) return
  const values = {}
  for (const el of document.querySelectorAll(
    '#screen input[id], #screen select[id]',
  )) {
    if (el.type !== 'file') values[el.id] = el.value
  }
  sessionStorage.view = JSON.stringify({
    ...currentView,
    id,
    revision: job.revision,
    status: job.status,
    values,
    preset: document.querySelector('.presets [aria-pressed=true]')?.id,
    colors: Array.from(
      document.querySelectorAll('#palette input'),
      (el) => el.value,
    ),
  })
})
function restore() {
  const raw = sessionStorage.view
  sessionStorage.removeItem('view')
  if (!raw) return false
  const saved = JSON.parse(raw)
  if (
    saved.id !== id ||
    saved.revision !== job.revision ||
    saved.status !== job.status ||
    !['range', 'style', 'pick', 'result', 'editor'].includes(saved.next)
  )
    return false
  const selection = saved.selection ?? job.selected
  if (
    ['style', 'pick'].includes(saved.next) &&
      (!Array.isArray(selection) ||
       (saved.next === 'style' && !selection.length) ||
       !selection.every((id) => job.state.subjects.some((s) => s.id === id)))
  )
    return false
  const frame =
    Number.isInteger(saved.frame) &&
    saved.frame >= 0 &&
    saved.frame < job.state.frames?.count
      ? saved.frame
      : 0
  show(saved.next, saved.subject, frame, selection)
  if (saved.preset && Object.hasOwn(session.presets, saved.preset)) {
    $(saved.preset).click()
    const colors = document.querySelectorAll('#palette input')
    if ([...colors].some((el, i) => el.value !== saved.colors[i])) {
      colors.forEach((el, i) => (el.value = saved.colors[i]))
      colors[0]?.dispatchEvent(new Event('input', { bubbles: true }))
    }
  }
  for (const [key, value] of Object.entries(saved.values)) {
    const el = $(key)
    if (
      !el?.matches('#screen input:not([type=file]), #screen select') ||
      el.value === value
    )
      continue
    el.value = value
    el.dispatchEvent(new Event('input'))
    el.dispatchEvent(new Event('change'))
  }
  return true
}
const stages = [
  t('Видео', 'Бейне'),
  t('Отрывок', 'Үзінді'),
  t('Герой', 'Кейіпкер'),
  t('Стиль', 'Мәнер'),
  t('Результат', 'Нәтиже'),
]
const names = {
  proxy: t('Готовим видео для браузера', 'Браузерге бейне дайындау'),
  probe: t('Проверяем видео', 'Бейнені тексеру'),
  extract: t('Извлекаем кадры', 'Кадрларды шығару'),
  draft: t('Создаём маски', 'Бетперде жасау'),
  subjects: t('Ищем героев', 'Кейіпкерлерді іздеу'),
  final: t('Уточняем контуры', 'Контурларды нақтылау'),
  check: t('Проверяем кадры', 'Кадрларды тексеру'),
  loop: t('Ищем цикл', 'Циклді іздеу'),
  paint: t('Рисуем кадры', 'Кадрларды бояу'),
  export: t('Готовим файлы', 'Файлдарды дайындау'),
}
const url = () => '/api/jobs/' + id
const file = (kind, i = 0, s = 0) =>
  url() + '/file/' + kind + '/' + i + '?subject=' + s
async function api(path, method = 'GET', body, headers = {}, signal) {
  const response = await fetch(path, {
    method,
    body,
    headers: { 'X-CSRF-Token': session?.csrf || '', ...headers },
    signal,
  })
  const data = await response.json()
  if (!response.ok) throw new Error(data.error || 'internal')
  return data
}
function handle(e) {
  if (e.name === 'AbortError') return
  if (e.message === 'missing') return expired()
  warn(e instanceof TypeError ? 'network' : e.message)
}
function reset() {
  localStorage.removeItem('job')
  location.reload()
}
async function remove() {
  if (
    !confirm(
      t(
        'Удалить видео и все результаты?',
        'Бейне мен барлық нәтижелер жойылсын ба?',
      ),
    )
  )
    return
  await api(url(), 'DELETE')
  reset()
}
function notices({ state, settings }) {
  const { warnings = [], shot, frames, device } = state
  const messages = []
  if (warnings.includes('shot_change') && shot && frames?.fps) {
    const seconds = (i) => (settings.start + i / frames.fps).toFixed(2)
    const range = `${seconds(shot.start)}–${seconds(shot.end)} с`
    messages.push(
      t(
        `Сцена сменилась. Оставили самый длинный фрагмент (${range}).`,
        `Көрініс ауысты. Ең ұзақ үзіндіні қалдырдық (${range}).`,
      ),
    )
  }
  if (warnings.includes('cuda_fallback')) {
    const used = { mixed: 'GPU + CPU', cuda: 'GPU', cpu: 'CPU' }[device] || 'CPU'
    messages.push(
      t(
        `После сбоя CUDA обработка продолжилась на процессоре. Использовано: ${used}.`,
        `CUDA қатесінен кейін өңдеу процессорда жалғасты. Қолданылған құрылғы: ${used}.`,
      ),
    )
  }
  return messages.length
    ? `<p role="status" class="notice">${messages.join(' ')}</p>`
    : ''
}
function page(step, title, body, subtitle = '') {
  clearTimeout(poll)
  controller?.abort()
  controller = new AbortController()
  warn()
  $('steps').innerHTML = stages
    .map(
      (name, i) =>
        `<li ${i === step ? 'aria-current="step"' : ''}><b>${i + 1}</b>${name}</li>`,
    )
    .join('')
  $('screen').innerHTML =
    `<div class="title"><div><h1 tabindex="-1">${title}</h1>${subtitle ? `<p>${subtitle}</p>` : ''}</div>
  ${id ? button('delete', t('Удалить', 'Жою')) : ''}</div>${body}`
  if (step >= 2 && !$('progress'))
    $('screen').querySelector('.title > div').insertAdjacentHTML('beforeend', notices(job))
  if (id) $('delete').onclick = () => remove().catch(handle)
  document.querySelector('h1').focus({ preventScroll: true })
  window.scrollTo(0, 0)
  return controller.signal
}
function expired() {
  clearTimeout(expiry)
  id = null
  localStorage.removeItem('job')
  page(
    0,
    stages[0],
    `<div class="panel stack center"><h2>${errors.missing}</h2>${button('reset', t('Новое видео', 'Жаңа бейне'), true)}</div>`,
  )
  $('reset').onclick = reset
}
function upload() {
  const { ttl, upload } = session.limits
  const signal = page(
    0,
    t('Загрузите видео', 'Бейне жүктеңіз'),
    `
  <div class="panel">
    <div id="drop" class="drop">
      <i class="corner"></i><i class="corner"></i><i class="corner"></i><i class="corner"></i>
      <svg id="film" viewBox="0 0 90 80" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">
        <g transform="rotate(-9 44 40)"><rect x="9" y="10" width="66" height="55" rx="8" fill="#edf1ff"/>
        <path d="M10 21h64M10 54h64M23 11v9m13-9v9m13-9v9m13-9v9M23 55v9m13-9v9m13-9v9"/>
        <path fill="currentColor" d="M37 30v15l12-7.5z"/></g>
        <circle cx="69" cy="57" r="16" fill="currentColor" stroke="white" stroke-width="3"/>
        <path stroke="white" d="M69 51v12m-6-6h12"/>
      </svg>
      <video id="local" muted playsinline controls></video>
      <h2 id="filename">${t('Перетащите видео сюда', 'Бейнені осында сүйреп әкеліңіз')}</h2>
      <p id="details">MP4, MOV, WebM, AVI, MKV · ${t('до ' + bytes(upload), bytes(upload) + ' дейін')}</p>
      <input id="input" hidden type="file" accept="video/*,.mkv,.avi,.mov">
      ${button('browse', t('Выбрать файл', 'Файл таңдау'), true)}
    </div>
    <div class="consent">
      <label class="check"><input id="rights" type="checkbox">${t('У меня есть право использовать это видео', 'Бұл бейнені пайдалануға құқығым бар')}</label>
      <button id="send" class="primary" hidden>${t('Продолжить', 'Жалғастыру')} →</button>
    </div>
  </div>
  <p class="note"><svg viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="1.8"><rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3m-4 4v3"/></svg>
  ${t('Видео и результаты удалятся через', 'Бейне мен нәтижелер')} ${ttl % 3600 ? ttl + ' с' : ttl / 3600 + t(' ч', ' сағ')}${t('.', ' кейін жойылады.')}</p>`,
    t(
      'Выберите отрывок и превратите героя в рисованную анимацию.',
      'Үзіндіні таңдап, кейіпкерді салынған анимацияға айналдырыңыз.',
    ),
  )
  let selected, src
  const drop = $('drop')
  signal.addEventListener('abort', () => URL.revokeObjectURL(src))
  function select(f) {
    if (!f) return
    warn()
    if (!f.size || f.size > upload) return warn(f.size ? 'size' : 'empty')
    selected = f
    URL.revokeObjectURL(src)
    $('local').src = src = URL.createObjectURL(f)
    $('film').hidden = true
    $('filename').textContent = f.name
    $('details').textContent = bytes(f.size)
    $('browse').textContent = t('Заменить', 'Ауыстыру')
    $('browse').className = ''
    $('send').hidden = false
    $('send').disabled = !$('rights').checked
  }
  $('browse').onclick = () => $('input').click()
  $('input').onchange = (e) => select(e.target.files[0])
  $('rights').onchange = (e) => ($('send').disabled = !e.target.checked)
  drop.ondragover = (e) => {
    e.preventDefault()
    drop.classList.add('active')
  }
  drop.ondragleave = () => drop.classList.remove('active')
  drop.ondrop = (e) => {
    e.preventDefault()
    drop.classList.remove('active')
    select(e.dataTransfer.files[0])
  }
  $('send').onclick = async () => {
    if (!selected || !$('rights').checked) return warn('rights')
    const signal = page(
      0,
      t('Загрузка видео', 'Бейне жүктелуде'),
      `<div class="panel stack center"><progress></progress>${button('stop', t('Отменить', 'Бас тарту'))}</div>`,
    )
    $('stop').onclick = upload
    try {
      const data = await api(
        '/api/jobs',
        'POST',
        selected,
        { 'X-Rights': '1' },
        signal,
      )
      id = localStorage.job = data.id
      await refresh()
    } catch (e) {
      if (!signal.aborted) {
        upload()
        handle(e)
      }
    }
  }
}
function range() {
  const cfg = job.settings,
    l = session.limits,
    d = job.info.duration
  const end = cfg.end || Math.min(d, l.seconds, l.frames / cfg.fps)
  const number = (k, label, v) =>
    `<label>${label}<input type="number" id="${k}" min="0" max="${d}" step="0.01" value="${v}"></label>`
  const signal = page(
    1,
    t('Выберите отрывок', 'Үзіндіні таңдаңыз'),
    `
  <div class="grid"><div class="panel stack">
    <div class="stage"><video id="video" src="${file('source')}" controls playsinline muted></video></div>
    <div id="strip" class="strip"><canvas width="1000" height="90"></canvas><div id="span"><i id="left"></i><i id="right"></i></div></div>
    <div class="between"><output id="summary"></output>${button('play', t('Проиграть отрывок', 'Үзіндіні ойнату'))}</div>
  </div><div class="panel stack">
    <h2>${stages[1]}</h2>
    <div class="two">${number('start', t('Начало, с', 'Басы, с'), cfg.start)}${number('end', t('Конец, с', 'Соңы, с'), end)}</div>
    <label>${t('Кадров в секунду', 'Секундына кадр саны')}<input id="fps" type="number" min=".1" max="120" step=".1" value="${cfg.fps}"></label>
    <label>${t('Длинная сторона, px', 'Ұзын жағы, px')}<select id="side">${[
      ...new Set([320, 480, 640, 800, 960, l.working]),
    ]
      .filter((n) => n <= l.working)
      .map(
        (n) =>
          `<option ${n === Math.min(cfg.max_side, l.working) ? 'selected' : ''}>${n}</option>`,
      )
      .join('')}</select></label>
    <p>${t('До', 'Шегі')} ${l.seconds} с · ${l.frames} ${t('кадров', 'кадр')}</p>
    ${button('draft', t('Создать черновик', 'Нобай жасау'), true)}
  </div></div>`,
    `${job.info.width} × ${job.info.height} · ${d.toFixed(2)} с`,
  )
  const video = $('video'),
    strip = $('strip'),
    span = $('span')
  const values = () =>
    Object.fromEntries(['start', 'end', 'fps'].map((k) => [k, +$(k).value]))
  let playing = false
  function change(k) {
    const { start, end, fps } = values(),
      length = end - start
    span.style.left = Math.max(0, Math.min(100, (start / d) * 100)) + '%'
    span.style.right = Math.max(0, Math.min(100, (1 - end / d) * 100)) + '%'
    const valid =
      start >= 0 &&
      end <= d &&
      length > 0 &&
      length <= l.seconds &&
      fps >= 0.1 &&
      fps <= 120 &&
      fps * length <= l.frames
    $('draft').disabled = !valid
    $('play').disabled = !valid
    $('summary').textContent = valid
      ? `${length.toFixed(2)} с · ${t('Кадры', 'Кадрлар')} · ${Math.ceil(length * fps)}`
      : fps * length > l.frames
        ? errors.frames
        : errors.range
    if (k && k !== 'fps') {
      playing = false
      video.pause()
      video.currentTime = Math.min(d, Math.max(0, k === 'start' ? start : end))
    }
  }
  for (const k of ['start', 'end', 'fps']) $(k).oninput = () => change(k)
  change()
  video.onloadedmetadata = () => (video.currentTime = cfg.start)
  video.onerror = () => {
    if (signal.aborted) return
    if (!job.info.proxy && !job.state.frames) {
      $('play').textContent = t(
        'Подготовить для браузера',
        'Браузерге дайындау',
      )
      $('play').onclick = () => submit({ op: 'proxy' })
      if (!job.error)
        $('error').textContent = t(
          'Браузер не читает этот формат. Можно создать копию для просмотра.',
          'Браузер бұл пішімді оқымайды. Көруге арналған көшірме жасаңыз.',
        )
    } else {
      $('play').disabled = true
      warn('video')
    }
  }
  $('play').onclick = () => {
    playing = true
    video.currentTime = values().start
    video.play().catch(handle)
  }
  video.ontimeupdate = () => {
    if (playing && video.currentTime >= values().end) {
      video.pause()
      playing = false
    }
  }
  strip.onpointerdown = (e) => {
    const rect = strip.getBoundingClientRect(),
      time = (x) => Math.min(d, Math.max(0, ((x - rect.left) / rect.width) * d))
    const k =
      e.target.id === 'left' ? 'start' : e.target.id === 'right' ? 'end' : null
    if (!k) {
      video.currentTime = time(e.clientX)
      return
    }
    strip.setPointerCapture(e.pointerId)
    strip.onpointermove = (event) => {
      $(k).value = Math.min(d, +time(event.clientX).toFixed(2))
      change(k)
    }
    strip.onlostpointercapture = () => (strip.onpointermove = null)
  }
  const thumb = document.createElement('video'),
    ctx = strip.querySelector('canvas').getContext('2d')
  const tiles = window.innerWidth < 600 ? 5 : 10,
    tile = 1000 / tiles
  thumb.muted = true
  let n = 0
  thumb.onloadeddata = () => (thumb.currentTime = d / (tiles * 2))
  thumb.onseeked = () => {
    const w = Math.min(thumb.videoWidth, (thumb.videoHeight * tile) / 90),
      h = (w * 90) / tile
    ctx.drawImage(
      thumb,
      (thumb.videoWidth - w) / 2,
      (thumb.videoHeight - h) / 2,
      w,
      h,
      n * tile,
      0,
      tile,
      90,
    )
    if (++n < tiles) thumb.currentTime = (d * (n + 0.5)) / tiles
  }
  thumb.src = file('source')
  signal.addEventListener('abort', () => {
    thumb.removeAttribute('src')
    thumb.load()
    video.pause()
  })
  $('draft').onclick = () =>
    submit({
      op: 'draft',
      settings: { ...values(), max_side: +$('side').value, loop_choice: 0 },
    })
}
async function submit(body, path = '', method = 'POST') {
  try {
    await api(url() + path, method, path ? body : JSON.stringify(body))
    await refresh()
  } catch (e) {
    handle(e)
  }
}
// Only the mask stages run models; the rest is always the processor.
function hardware(live, stage) {
  const cpu = t('Считает процессор', 'Процессор есептеп жатыр')
  if (['extract', 'subjects', 'loop', 'paint', 'export'].includes(stage))
    return cpu
  if (!['draft', 'final', 'check'].includes(stage) || !live?.device) return ''
  if (live.fallback) return cpu
  return {
    cuda: t('Считает видеокарта', 'Бейнекарта есептеп жатыр'),
    cpu,
    mixed: t(
      'Считают видеокарта и процессор',
      'Бейнекарта мен процессор есептеп жатыр',
    ),
  }[live.device]
}
let speed
// Speed seen in this run, else the time this stage took last time, else nothing.
function remaining() {
  const { stage, done, total, live } = job
  if (!stage || total < 2 || done >= total) return null
  const run = [id, job.op, stage, total].join()
  const now = performance.now()
  if (speed?.run !== run || done < speed.done) speed = { run, done, now }
  const passed = (now - speed.now) / 1000,
    made = done - speed.done
  if (made > 0 && passed >= 2) return ((total - done) * passed) / made
  const before = live?.timing?.[stage] ?? job.state?.timing?.[stage]
  return before > 0 ? (before * (total - done)) / total : null
}
const duration = (s) =>
  s < 90
    ? Math.max(5, Math.round(s / 5) * 5) + ' с'
    : Math.round(s / 60) + ' мин'
function estimate(seconds) {
  const { op, stage, live, state } = job
  const stages = op === 'draft'
    ? ['extract', 'draft', 'subjects']
    : ['final', 'check', 'loop', 'paint', 'export']
  const later = stages.slice(stages.indexOf(stage) + 1)
    .map((name) => live?.timing?.[name] ?? state?.timing?.[name])
  if (
    stages.includes(stage) && later.length &&
    later.every((time) => Number.isFinite(time) && time > 0)
  ) {
    const total = later.reduce((sum, time) => sum + time, seconds)
    return t('До конца обработки: около ', 'Өңдеу аяқталғанға дейін шамамен ') +
      duration(total)
  }
  return t('Осталось на этом этапе: около ', 'Осы кезеңде қалғаны: шамамен ') +
    duration(seconds)
}
function progress() {
  const { op, status, position, done, total, stage } = job
  if (!$('progress')) {
    page(
      op === 'probe' ? 0 : ['draft', 'proxy'].includes(op) ? 1 : 3,
      t('Обработка', 'Өңдеу'),
      `
    <section class="panel stack center" id="progress">
      <h2 aria-live="polite" id="stage"></h2><progress id="bar"></progress><output id="count"></output>
      <p id="device"></p><p id="remaining"></p>
      ${button('cancel', t('Отменить', 'Бас тарту'))}
    </section>`,
    )
    $('cancel').onclick = () =>
      api(url() + '/cancel', 'POST')
        .then(() => ($('cancel').disabled = true))
        .catch(handle)
  }
  $('stage').textContent = position
    ? t('Место в очереди', 'Кезектегі орын') + ' · ' + position
    : names[stage || op] || t('Подготовка', 'Дайындау')
  $('count').textContent = total ? `${done} / ${total}` : ''
  if (total) {
    $('bar').max = total
    $('bar').value = done
  } else $('bar').removeAttribute('value')
  $('device').textContent = position ? '' : hardware(job.live, stage)
  const seconds = position ? null : remaining()
  $('remaining').textContent = seconds === null ? '' : estimate(seconds)
  $('cancel').disabled = status === 'cancel'
  poll = setTimeout(refresh, 850)
}
function show(next, subject = job?.selected?.[0], frame = 0, selection) {
  currentView = { next, subject, frame, selection: selection ?? [...(job?.selected || [])] }
  const uploadAsset = (name, blob) => api(url() + '/' + name, 'PUT', blob)
  const ctx = { page, job, file, session, uploadAsset, show, submit, subject, frame, handle, view: currentView }
  return { range, pick, style, result, editor, upload }[next](ctx)
}
async function refresh() {
  clearTimeout(poll)
  try {
    job = await api(url())
    warn()
    if (
      ['queued', 'running', 'cancel', 'editing', 'upload'].includes(job.status)
    )
      return progress()
    clearTimeout(expiry)
    const current = id
    expiry = setTimeout(
      () => {
        if (current === id) refresh()
      },
      Math.min(
        2147483647,
        Math.max(1000, job.expires * 1000 - Date.now() + 500),
      ),
    )
    if (!job.info.duration) {
      page(
        0,
        stages[0],
        `<section class="panel stack center"><h2>${job.error ? errors[job.error] || errors.internal : t('Отменено', 'Бас тартылды')}</h2>${button('again', t('Другое видео', 'Басқа бейне'), true)}</section>`,
      )
      $('again').onclick = () => api(url(), 'DELETE').then(reset).catch(handle)
      return
    }
    if (!restore())
      show(
        job.state.exports?.length
          ? 'result'
          : job.state.frames
            ? 'pick'
            : 'range',
      )
    if (job.error) warn(job.error)
    if (job.status === 'cancelled')
      $('error').textContent = t(
        'Обработка отменена.',
        'Өңдеуден бас тартылды.',
      )
  } catch (e) {
    handle(e)
    if (id) poll = setTimeout(refresh, 3000)
  }
}
document.documentElement.lang = lang
for (const key of ['ru', 'kk']) {
  $(key).setAttribute('aria-pressed', key === lang)
  $(key).onclick = () => {
    if (key !== lang) {
      localStorage.lang = key
      location.reload()
    }
  }
}
try {
  session = await api('/api/session')
  if (id) await refresh()
  else upload()
} catch (e) {
  handle(e)
}
