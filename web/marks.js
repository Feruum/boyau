// Clicks "this is the hero" / "this is not the hero", shared by two screens.
import { $, t, button, point, warn } from './common.js'

const limit = 200
// Small frames get a finer canvas, so that the marks stay sharp on screen.
export const sharp = (width) => Math.max(1, Math.ceil(960 / width))
const yes = t('Это герой', 'Бұл кейіпкер')
const no = t('Это не герой', 'Бұл кейіпкер емес')

// Shape and sign differ, so the two kinds read without colour.
const glyph = (positive) =>
  positive
    ? '<svg class="glyph" viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="8.5" fill="#fff" stroke="#191c26" stroke-width="2"/><path d="M10 5.5v9M5.5 10h9" stroke="#191c26" stroke-width="2.4"/></svg>'
    : '<svg class="glyph" viewBox="0 0 20 20" aria-hidden="true"><path d="M2 2h16v16H2z" fill="#191c26" stroke="#fff" stroke-width="2"/><path d="m6 6 8 8m0-8-8 8" stroke="#fff" stroke-width="2.4"/></svg>'

export const canTrack = (state) =>
  state.tracker_available ?? state.tracker !== 'none'

const pendingMarks = (state, points) =>
  JSON.stringify(points) !== JSON.stringify(state.points || []) ||
  (points.length > 0 && state.points_applied !== true)

// Points not yet sent survive a reload and the step to the style screen.
export function stored(job) {
  const { start, end, fps, max_side } = job.settings
  const key = JSON.stringify([job.id, start, end, fps, max_side])
  const done = job.state.points || []
  const saved = JSON.parse(sessionStorage.marks || 'null')
  const points = saved?.key === key ? saved.points : done
  return {
    key,
    points,
    pending: pendingMarks(job.state, points),
  }
}

export function marks({
  job,
  canvas,
  bar,
  panel,
  idle,
  frame,
  view,
  onsubject = () => {},
  redraw,
  onmode = () => {},
  apply,
  brush,
}) {
  const subject = () => view.subject
  const none = !canTrack(job.state)
  const many = job.state.subjects.length > 1
  let { key, points } = stored(job)
  let mode = '',
    keys = false,
    cursor = [0.5, 0.5]
  const history = []

  bar.innerHTML = `
    <div class="row" id="active-hero" role="group">
      <span>${t('Активный герой', 'Белсенді кейіпкер')}</span>
    </div>
    <div class="row modes" role="group" aria-label="${t('Отметки', 'Белгілер')}">
      ${button('mark-off', idle)}
      ${button('mark-yes', glyph(true) + yes)}
      ${button('mark-no', glyph(false) + no)}
    </div>
    ${
      none
        ? `<p class="notice">${t('Отслеживание недоступно. После обработки маску можно поправить кистью.', 'Бақылау қолжетімсіз. Өңдеуден кейін бетпердені қылқаламмен түзетуге болады.')}</p>${brush ? button('mark-brush', t('Открыть кисть', 'Қылқаламды ашу')) : ''}`
        : `<p id="mark-hint">${t('Пропала часть героя или прихватился фон? Выберите отметку и нажмите на картинку.', 'Кейіпкердің бір бөлігі жоғалды ма, әлде фон қалып қойды ма? Белгіні таңдап, суретті басыңыз.')}</p>`
    }`
  panel.innerHTML = `
    <h2>${t('Отметки', 'Белгілер')}</h2>
    <ul id="mark-list" class="marklist"></ul>
    <p id="mark-state" role="status"></p>
    ${button('mark-undo', t('Отменить действие', 'Әрекетті қайтару'))}
    ${button('mark-apply', t('Пересчитать с отметками', 'Белгілермен қайта есептеу'), true)}`
  panel.hidden = none && !points.length

  const active = $('active-hero')
  active.setAttribute('aria-label', active.firstElementChild.textContent)
  for (const s of job.state.subjects) {
    const chip = document.createElement('button')
    chip.innerHTML = '<i class="dot"></i>' + s.id
    chip.setAttribute('aria-label', t('Герой ', 'Кейіпкер ') + s.id)
    chip.firstChild.style.backgroundColor = s.color
    chip.value = s.id
    chip.onclick = () => {
      view.subject = s.id
      list()
      onsubject()
      redraw()
    }
    active.append(chip)
  }
  function save() {
    sessionStorage.marks = JSON.stringify({ key, points })
  }
  function change(next) {
    history.push(points)
    points = next
    save()
    list()
    redraw()
  }
  function list() {
    active.hidden = view.selection.length < 2
    for (const chip of active.querySelectorAll('button')) {
      chip.hidden = !view.selection.includes(+chip.value)
      chip.setAttribute('aria-pressed', +chip.value === subject())
    }
    if ($('mark-brush')) $('mark-brush').disabled = !job.selected.includes(subject())
    $('mark-list').innerHTML = points
      .map((p, i) => {
        const name =
          `${t('Кадр', 'Кадр')} ${p.frame + 1} · ${p.positive ? yes : no}` +
          (many ? ` · ${t('герой', 'кейіпкер')} ${p.subject}` : '')
        return `<li>${glyph(p.positive)}<span>${name}</span><button data-i="${i}" aria-label="${t('Убрать отметку', 'Белгіні алып тастау')}: ${name}">${t('Убрать', 'Алу')}</button></li>`
      })
      .join('')
    const pending = pendingMarks(job.state, points)
    $('mark-state').textContent = pending
      ? t('Отметки ещё не учтены.', 'Белгілер әлі ескерілмеді.')
      : points.length
        ? t('Отметки учтены.', 'Белгілер ескерілді.')
        : t('Отметок пока нет.', 'Әзірге белгі жоқ.')
    $('mark-undo').disabled = !history.length
    $('mark-apply').disabled = none || !pending || !subject()
  }
  function add() {
    const id = subject()
    if (!id)
      return ($('mark-state').textContent = t(
        'Сначала выберите героя.',
        'Алдымен кейіпкерді таңдаңыз.',
      ))
    if (points.length >= limit) return warn('points')
    const [x, y] = cursor.map((v) => Math.round(v * 10000) / 10000)
    change([
      ...points,
      { subject: id, frame: frame(), x, y, positive: mode === 'yes' },
    ])
  }
  function setMode(value) {
    mode = none ? '' : value
    for (const [id, v] of [
      ['mark-off', ''],
      ['mark-yes', 'yes'],
      ['mark-no', 'no'],
    ]) {
      $(id).setAttribute('aria-pressed', v === mode)
      $(id).disabled = none && !!v
    }
    if ($('mark-hint') && mode)
      $('mark-hint').textContent = t(
        'Нажмите на картинку. С клавиатуры: стрелки двигают прицел, Shift быстрее, Enter или пробел ставит отметку.',
        'Суретті басыңыз. Пернетақтадан: көрсеткілер нысананы жылжытады, Shift жылдамдатады, Enter немесе бос орын белгі қояды.',
      )
    canvas.classList.toggle('marking', !!mode)
    onmode(mode)
    redraw()
  }

  $('mark-off').onclick = () => setMode('')
  $('mark-yes').onclick = () => setMode('yes')
  $('mark-no').onclick = () => setMode('no')
  if ($('mark-brush')) $('mark-brush').onclick = brush
  $('mark-list').onclick = (e) => {
    const el = e.target.closest('button')
    if (!el) return
    const i = +el.dataset.i
    change(points.filter((_, k) => k !== i))
    // The pressed button is gone, keep the keyboard inside the list.
    const rest = $('mark-list').querySelectorAll('button')
    ;(rest[Math.min(i, rest.length - 1)] || $('mark-undo')).focus()
  }
  $('mark-undo').onclick = () => {
    points = history.pop()
    save()
    list()
    redraw()
  }
  $('mark-apply').onclick = () => apply(points)

  canvas.tabIndex = 0
  canvas.addEventListener('pointerdown', () => (keys = false))
  canvas.addEventListener('click', (e) => {
    if (!mode || frame() == null) return
    const [x, y] = point(e, canvas)
    cursor = [x / canvas.width, y / canvas.height].map((v) =>
      Math.max(0, Math.min(1, v)),
    )
    add()
  })
  canvas.addEventListener('keydown', (e) => {
    if (!mode || frame() == null) return
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      keys = true
      add()
      return
    }
    const move = {
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
      ArrowUp: [0, -1],
      ArrowDown: [0, 1],
    }[e.key]
    if (!move) return
    e.preventDefault()
    keys = true
    const step = e.shiftKey ? 0.05 : 0.01
    cursor = cursor.map((v, i) =>
      Math.max(0, Math.min(1, v + move[i] * step)),
    )
    redraw()
  })
  canvas.addEventListener('blur', () => {
    keys = false
    redraw()
  })

  // Drawn over the frame by the owner of the canvas, in screen-sized units.
  function paint(ctx) {
    const unit = canvas.width / (canvas.clientWidth || canvas.width)
    const at = (x, y, draw) => {
      ctx.save()
      ctx.setTransform(1, 0, 0, 1, 0, 0)
      ctx.translate(x * canvas.width, y * canvas.height)
      ctx.scale(unit, unit)
      draw()
      ctx.restore()
    }
    const line = (width, color) => {
      ctx.lineWidth = width
      ctx.strokeStyle = color
      ctx.stroke()
    }
    for (const p of points) {
      if (p.frame !== frame() || (subject() && p.subject !== subject()))
        continue
      at(p.x, p.y, () => {
        ctx.beginPath()
        if (p.positive) ctx.arc(0, 0, 11, 0, Math.PI * 2)
        else ctx.rect(-10, -10, 20, 20)
        ctx.fillStyle = p.positive ? 'white' : '#191c26'
        ctx.fill()
        line(3, p.positive ? '#191c26' : 'white')
        ctx.beginPath()
        for (const [a, b, c, d] of p.positive
          ? [
              [0, -6, 0, 6],
              [-6, 0, 6, 0],
            ]
          : [
              [-5, -5, 5, 5],
              [5, -5, -5, 5],
            ]) {
          ctx.moveTo(a, b)
          ctx.lineTo(c, d)
        }
        line(3, p.positive ? '#191c26' : 'white')
      })
    }
    if (mode && keys)
      at(...cursor, () => {
        ctx.beginPath()
        ctx.arc(0, 0, 14, 0, Math.PI * 2)
        ctx.moveTo(-22, 0)
        ctx.lineTo(22, 0)
        ctx.moveTo(0, -22)
        ctx.lineTo(0, 22)
        line(4, 'black')
        line(2, 'white')
      })
  }

  list()
  setMode('')
  return { paint, setMode, update: list, none }
}
