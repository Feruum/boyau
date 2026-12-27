<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="media/logo-dark.svg">
    <img src="media/logo.svg" alt="Boyau" width="360">
  </picture>
</p>

<p align="center">
  <b>Video in, painted animation out.</b><br>
  Boyau cuts the hero out of a video and paints every frame in brush strokes, on a transparent background.
</p>

<p align="center"><a href="README.ru.md">Русский</a> · <a href="docs/GUIDE.md">Full guide (in Russian)</a></p>

<p align="center">
  <a href="media/qara-zhorga.mp4"><img src="media/qara-zhorga.webp" alt="Three dancers in a Qara Zhorga dance, filmed and painted" width="49%"></a>
  <a href="media/saiga.mp4"><img src="media/saiga.webp" alt="A herd made from one saiga" width="49%"></a>
  <a href="media/leopard.mp4"><img src="media/leopard.webp" alt="A snow leopard walking through different places" width="49%"></a>
  <a href="media/fight.mp4"><img src="media/fight.webp" alt="A fight painted in different styles" width="49%"></a>
</p>

<p align="center">Boyau cut out and painted every hero in these films. Click a picture to open the film with sound.<br>
  Vertical versions: <a href="media/qara-zhorga-9x16.mp4">Qara Zhorga</a>, <a href="media/saiga-9x16.mp4">saiga</a>, <a href="media/leopard-9x16.mp4">leopard</a>, <a href="media/fight-9x16.mp4">fight</a>.</p>

## What it does

- **Finds the hero by itself.** Pick one or several, each gets its own layer.
- **Paints in five styles:** Steppe, Gold, Night, Ink and Poster. You can change the palette and the brush size.
- **Changes the brush and the material:** strokes that follow the form, separate strokes, watercolour, paper, canvas, felt, an ink outline and the Kazakh ram's horn ornament.
- **Moves like hand-drawn animation:** on twos or threes, with a living line.
- **Finds a loop** in repeating motion, so the animation can run forever.
- **Checks itself.** It flags doubtful frames, and you fix them with a click or a brush.
- **Puts the hero in a scene:** a colour or your own photo behind it, a shadow, a herd of up to twelve copies.
- **Makes a clip** for TikTok and Reels: 9:16, 1:1 or 16:9, with repeats and sound.
- **Exports** MP4 with a background, transparent WebM, animated WebP, PNG frames, sprite atlases and an HTML player.

## Where the AI is

Neural networks only find the hero and cut it out: SAM 2.1 and BiRefNet. Plain algorithms do the painting: Kuwahara filters, Hertzmann-style strokes and a colour palette. The motion and the faces come from your video, nothing is generated.

Everything runs on your own computer. Your video is not sent anywhere.

## Run it

You need Linux, Python 3.12 and ffmpeg.

```sh
git clone https://github.com/Feruum/boyau
cd boyau
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[cpu,server,dev]'
python scripts/download_models.py
python -m boyau.server
```

Open [127.0.0.1:8300](http://127.0.0.1:8300/). The interface is in Russian and Kazakh.

![The Boyau interface](media/interface.png)

An NVIDIA card makes it faster and more precise: 66 Full HD frames took 2 minutes 41 seconds on a laptop with an RTX 4060. See [docs/LICENSES.md](docs/LICENSES.md#runtime-selection-and-installation) for how to set up the card and the video tracker.

### From the command line

```sh
boyau run video.mp4 --start 1 --end 4 --quality final --mode loop --style steppe --look --out result
```

A vertical clip on your own background, with the original sound:

```sh
boyau run video.mp4 --background steppe.jpg --aspect 9:16 --repeat 5 --sound source --out result
```

## How it works

```text
video → frames → hero → precise mask → checks → loop → paint → files
```

| Folder | What is inside |
|---|---|
| `boyau/` | the engine and the command line |
| `boyau/server/` | the service: queue, limits, API |
| `web/` | the interface, no build step |
| `tests/` | engine and server tests |
| `docs/` | [guide](docs/GUIDE.md) (Russian), [engine contract](docs/CONTRACT.md), [licenses](docs/LICENSES.md) |

## About the films

The engine cut out and painted the heroes. A separate script did the editing, the transitions and the titles on top of its files. Custom backgrounds, the herd and the vertical format are also in the service.

The source footage and music belong to their owners and are shown as examples. Sources and photo authors are listed in [media/CREDITS.md](media/CREDITS.md).

## License

The code is under [MIT](LICENSE): use it, change it, sell it, just keep the license file. The films in `media/` are not covered. The models, libraries and font have their own licenses, listed in [docs/LICENSES.md](docs/LICENSES.md).
