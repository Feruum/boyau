<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="media/logo-dark.svg">
    <img src="media/logo.svg" alt="Boyau" width="360">
  </picture>
</p>

<p align="center">
  <b>Video in, painted animation out.</b><br>
  Boyau cuts the hero out of a video and paints every frame in brush dabs, on a transparent background.
</p>

<p align="center"><a href="README.md">Русский</a></p>

<p align="center">
  <a href="media/qara-zhorga.mp4"><img src="media/qara-zhorga.webp" alt="Qara Zhorga dance, video and painting" width="49%"></a>
  <a href="media/saigak.mp4"><img src="media/saigak.webp" alt="A herd made from one saiga" width="49%"></a>
</p>

## What it does

- Finds the hero by itself. Pick one or several, each gets its own layer.
- Paints in five styles, with your own palette and dab size.
- Changes the brush and the material: dabs along the form, separate strokes, watercolour, paper, canvas, felt, ink outline and the Kazakh ram's horn ornament.
- Animates on twos and threes, with a living line.
- Finds a loop in repeating motion.
- Flags doubtful frames, so you can fix them with a click or a brush.
- Exports transparent WebM, animated WebP, PNG frames, sprite atlases and an HTML player.

## Where the AI is

Neural networks (SAM 2.1 and BiRefNet) only find and cut out the hero. The painting is done by plain algorithms: Kuwahara filters, Hertzmann-style strokes and a colour palette. The motion stays exactly as filmed. Everything runs on your own machine.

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

Open [127.0.0.1:8300](http://127.0.0.1:8300/). The interface is in Russian and Kazakh. For NVIDIA setup see [docs/LICENSES.md](docs/LICENSES.md#runtime-selection-and-installation).

Source footage and music belong to their owners and are shown as examples. See [media/CREDITS.md](media/CREDITS.md).

## License

The code is under [MIT](LICENSE). The films in `media/` are not covered. Models, libraries and the font keep their own licenses, see [docs/LICENSES.md](docs/LICENSES.md).
