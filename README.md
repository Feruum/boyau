<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="media/logo-dark.svg">
    <img src="media/logo.svg" alt="Boyau" width="360">
  </picture>
</p>

<p align="center">
  <b>Видео на входе, рисованная анимация на выходе.</b><br>
  Движок вырезает героя из видео и рисует каждый кадр мазками. Фон прозрачный.
</p>

<p align="center"><a href="README.en.md">English</a> · <a href="docs/GUIDE.md">Подробный гид</a></p>

<p align="center">
  <a href="media/qara-zhorga.mp4"><img src="media/qara-zhorga.webp" alt="Танец қара жорға: видео и рисунок" width="49%"></a>
  <a href="media/saigak.mp4"><img src="media/saigak.webp" alt="Стадо, собранное из одного сайгака" width="49%"></a>
  <a href="media/bars.mp4"><img src="media/bars.webp" alt="Снежный барс на разных фонах" width="49%"></a>
  <a href="media/boy.mp4"><img src="media/boy.webp" alt="Бой в разных стилях" width="49%"></a>
</p>

<p align="center">Все герои в этих роликах вырезаны и нарисованы Boyau. Нажмите на картинку, чтобы открыть ролик со звуком.<br>
  Вертикальные версии: <a href="media/qara-zhorga-9x16.mp4">қара жорға</a>, <a href="media/saigak-9x16.mp4">сайгак</a>, <a href="media/bars-9x16.mp4">барс</a>, <a href="media/boy-9x16.mp4">бой</a>.</p>

## Что умеет

- **Находит героя сам.** Можно выбрать одного или нескольких, у каждого будет свой слой.
- **Рисует в пяти стилях:** Степь, Золото, Ночь, Тушь, Плакат. Палитру и размер мазка можно менять.
- **Ищет цикл** в повторяющемся движении, чтобы анимация шла по кругу.
- **Проверяет себя.** Подозрительные кадры отмечает, их можно поправить кликом или кистью.
- **Отдаёт готовые файлы:** прозрачный WebM, анимированный WebP, PNG по кадрам, атласы для сайта и HTML-плеер.

## Где тут ИИ

Нейросети только находят героя и вырезают его по контуру: SAM 2.1 и BiRefNet. Рисует обычный алгоритм: фильтр Кувахары и палитра. Поэтому движения и лица остаются из вашего видео, движок ничего не придумывает.

Всё считается на вашем компьютере, видео никуда не отправляется.

## Запуск

Нужны Linux, Python 3.12 и ffmpeg.

```sh
git clone https://github.com/Feruum/boyau
cd boyau
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[cpu,server,dev]'
python scripts/download_models.py
python -m boyau.server
```

Откройте [127.0.0.1:8300](http://127.0.0.1:8300/). Интерфейс на русском и казахском.

![Интерфейс Boyau](media/interface.png)

С видеокартой NVIDIA получается быстрее и точнее: 66 кадров Full HD заняли 2 минуты 41 секунду на ноутбуке с RTX 4060. Как подключить видеокарту и точное отслеживание, написано в [docs/LICENSES.md](docs/LICENSES.md#runtime-selection-and-installation).

### Из командной строки

```sh
boyau run video.mp4 --start 1 --end 4 --quality final --mode loop --style steppe --out result
```

## Как устроено

```text
видео → кадры → герой → точная маска → проверка → цикл → мазки → файлы
```

| Папка | Что внутри |
|---|---|
| `boyau/` | движок и командная строка |
| `boyau/server/` | сервис: очередь, лимиты, API |
| `web/` | интерфейс без сборки |
| `tests/` | тесты движка и сервера |
| `docs/` | [гид](docs/GUIDE.md), [контракт движка](docs/CONTRACT.md), [лицензии](docs/LICENSES.md) |

## Про ролики

Монтаж, смена фонов и стадо из одного сайгака собраны отдельным скриптом поверх файлов движка. В самом сервисе этих функций пока нет.

Исходные видео и музыка принадлежат их авторам и показаны как пример работы. Источники и авторы фотографий перечислены в [media/CREDITS.md](media/CREDITS.md).

## Лицензия

Код под [MIT](LICENSE): можно использовать, менять и продавать, сохранив файл лицензии. На ролики в `media/` она не распространяется. У моделей, библиотек и шрифта свои лицензии, они собраны в [docs/LICENSES.md](docs/LICENSES.md).
