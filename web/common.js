export const $ = (id) => document.getElementById(id)
export const lang = localStorage.lang === 'kk' ? 'kk' : 'ru'
export const t = (ru, kk) => (lang === 'kk' ? kk : ru)
export const esc = (value) =>
  String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('"', '&quot;')
export const bytes = (n) =>
  new Intl.NumberFormat(lang, { maximumFractionDigits: 1 }).format(
    n >= 1048576 ? n / 1048576 : n / 1024,
  ) + (n >= 1048576 ? ' МБ' : ' КБ')
export const button = (id, text, main = false) =>
  `<button id="${id}" class="${main ? 'primary' : ''}">${text}</button>`
export const options = (items, value) =>
  Object.entries(items)
    .map(
      ([k, v]) =>
        `<option value="${esc(k)}" ${k == value ? 'selected' : ''}>${esc(v)}</option>`,
    )
    .join('')
export const slide = (id, label, min, max, step, value) =>
  `<label><span class="between">${label}<output id="${id}Out">${value}</output></span><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}"></label>`
export function image(src) {
  const img = new Image()
  img.src = src
  return img.decode().then(() => img)
}
export function canvas(w, h) {
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  return c
}
export function point(event, c) {
  const r = c.getBoundingClientRect()
  return [
    ((event.clientX - r.left) * c.width) / r.width,
    ((event.clientY - r.top) * c.height) / r.height,
  ]
}
export function maskCanvas(img, color) {
  const c = canvas(img.width, img.height),
    ctx = c.getContext('2d')
  ctx.drawImage(img, 0, 0)
  const pixels = ctx.getImageData(0, 0, c.width, c.height)
  for (let i = 0; i < pixels.data.length; i += 4)
    pixels.data[i + 3] = pixels.data[i]
  ctx.putImageData(pixels, 0, 0)
  ctx.globalCompositeOperation = 'source-in'
  ctx.fillStyle = color
  ctx.fillRect(0, 0, c.width, c.height)
  return c
}
export const errors = {
  sound: t(
    'Выберите аудиофайл до 20 МБ и 10 минут.',
    '20 МБ және 10 минутқа дейінгі аудиофайлды таңдаңыз.',
  ),
  background: t(
    'Выберите фото JPEG, PNG или WebP до 12 МБ и 40 Мп.',
    '12 МБ және 40 Мп дейінгі JPEG, PNG немесе WebP фотосын таңдаңыз.',
  ),
  no_subject: t(
    'Герой не найден. Выберите отрывок, где он виден целиком.',
    'Кейіпкер табылмады. Ол толық көрінетін үзіндіні таңдаңыз.',
  ),
  busy: t(
    'Задание уже выполняется. Обновите страницу.',
    'Тапсырма орындалуда. Бетті жаңартыңыз.',
  ),
  worker: t(
    'Обработка прервалась. Запустите её ещё раз.',
    'Өңдеу тоқтады. Қайта іске қосыңыз.',
  ),
  rights: t(
    'Подтвердите право на видео.',
    'Бейнені пайдалану құқығын растаңыз.',
  ),
  size: t('Проверьте размер файла.', 'Файл өлшемін тексеріңіз.'),
  empty: t('Файл пуст.', 'Файл бос.'),
  jobs: t(
    'Достигнут лимит заданий. Удалите старое или попробуйте позже.',
    'Тапсырма саны шегіне жетті. Ескісін жойыңыз немесе кейін қайталаңыз.',
  ),
  video: t(
    'Не удалось прочитать видео. Попробуйте MP4 с H.264.',
    'Бейне оқылмады. H.264 кодегі бар MP4 қолданып көріңіз.',
  ),
  resolution: t(
    'Разрешение видео слишком большое.',
    'Бейне ажыратымдылығы тым жоғары.',
  ),
  range: t(
    'Проверьте начало и конец отрывка.',
    'Үзіндінің басы мен соңын тексеріңіз.',
  ),
  frames: t(
    'Сократите отрывок или уменьшите частоту кадров.',
    'Үзіндіні қысқартыңыз немесе кадр жиілігін азайтыңыз.',
  ),
  disk: t(
    'Место на диске закончилось. Удалите задание или попробуйте позже.',
    'Дискіде орын жоқ. Тапсырманы жойыңыз немесе кейін қайталаңыз.',
  ),
  settings: t('Проверьте настройки.', 'Параметрлерді тексеріңіз.'),
  points: t(
    'Проверьте отметки. Их может быть не больше 200.',
    'Белгілерді тексеріңіз. Олар 200-ден аспауы керек.',
  ),
  restart: t(
    'Сервер перезапущен. Запустите обработку ещё раз.',
    'Сервер қайта іске қосылды. Өңдеуді қайталаңыз.',
  ),
  timeout: t(
    'Время обработки истекло. Попробуйте более короткий отрывок.',
    'Өңдеу уақыты бітті. Қысқа үзінді таңдаңыз.',
  ),
  csrf: t(
    'Обновите страницу и повторите попытку.',
    'Бетті жаңартып, қайталаңыз.',
  ),
  missing: t(
    'Срок хранения истёк или задание удалено.',
    'Сақтау мерзімі аяқталды немесе тапсырма жойылды.',
  ),
  network: t(
    'Нет связи с сервером. Проверьте соединение.',
    'Сервермен байланыс жоқ. Қосылымды тексеріңіз.',
  ),
  internal: t(
    'Не удалось обработать видео. Повторите попытку.',
    'Бейнені өңдеу мүмкін болмады. Қайталап көріңіз.',
  ),
}
export function warn(code = '') {
  $('error').textContent = code ? errors[code] || errors.internal : ''
}
