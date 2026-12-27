import re
from dataclasses import asdict, dataclass

from .presets import PRESETS

ASPECTS = {"9:16": (1080, 1920), "1:1": (1080, 1080), "16:9": (1920, 1080)}
BRUSHES = ("classic", "flow", "strokes", "watercolor")
TEXTURES = ("none", "paper", "canvas", "grain", "impasto", "felt")

@dataclass
class Settings:
    start: float = 0
    end: float | None = None
    fps: float = 12.5
    max_side: int = 960
    quality: str = "draft"
    mode: str = "loop"
    loop_choice: int = 0
    style: str = "steppe"
    dab: int = 4
    contrast: float = 1.0
    saturation: float = 1.0
    edge: float = 1.0
    palette: list[str] | None = None
    # Effects. The defaults leave the classic picture untouched.
    brush: str = "classic"
    texture: str = "none"
    texture_amount: float = 0.5
    outline: float = 0.0
    steady: float = 0.0
    hold: int = 1
    boil: float = 0.0
    ornament: float = 0.0
    light: float = 0.0
    mobile_scale: float = 0.5
    webp_quality: int = 82
    background: str | None = None
    background_paint: bool = True
    shadow: float = 0.0
    herd: int = 1
    herd_spread: float = 0.5
    aspect: str | None = None
    repeat: int = 1
    sound: str = "none"

    def __post_init__(self):
        for key, low, high, integer in (
            ("start", 0, 86400, False),
            ("end", 0, 86400, False),
            ("fps", 0.1, 120, False),
            ("max_side", 32, 4096, True),
            ("loop_choice", 0, 1000, True),
            ("dab", 1, 32, True),
            ("contrast", 0, 4, False),
            ("saturation", 0, 4, False),
            ("edge", 0, 4, False),
            ("texture_amount", 0, 1, False),
            ("shadow", 0, 1, False),
            ("herd", 1, 12, True),
            ("repeat", 1, 20, True),
            ("herd_spread", 0, 1, False),
            ("outline", 0, 1, False),
            ("steady", 0, 1, False),
            ("hold", 1, 3, True),
            ("boil", 0, 1, False),
            ("light", 0, 1, False),
            ("ornament", 0, 1, False),
            ("mobile_scale", 0.01, 1, False),
            ("webp_quality", 1, 100, True),
        ):
            val = getattr(self, key)
            if key == "end" and val is None:
                continue
            if (
                type(val) not in ((int,) if integer else (int, float))
                or not low <= val <= high
            ):
                raise ValueError(key)
        if self.end is not None and self.end <= self.start:
            raise ValueError("end")
        if (
            self.quality not in ("draft", "final")
            or self.mode not in ("loop", "range", "pingpong")
            or not isinstance(self.style, str)
            or self.style not in PRESETS
        ):
            raise ValueError("quality, mode or style")
        if self.brush not in BRUSHES or self.texture not in TEXTURES:
            raise ValueError("brush or texture")
        if type(self.background_paint) is not bool:
            raise ValueError("background_paint")
        if self.background is not None and (
            not isinstance(self.background, str)
            or not re.fullmatch(r"photo|#[0-9a-fA-F]{6}", self.background)
        ):
            raise ValueError("background")
        if self.aspect is not None and self.aspect not in tuple(ASPECTS):
            raise ValueError("aspect")
        if self.sound not in ("none", "source", "file"):
            raise ValueError("sound")
        p = self.palette
        if p is not None and (
            not isinstance(p, list)
            or not 3 <= len(p) <= 6
            or not all(
                isinstance(c, str) and re.fullmatch("#[0-9a-fA-F]{6}", c) for c in p
            )
        ):
            raise ValueError("palette")

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.keys() - cls.__dataclass_fields__.keys():
            raise ValueError("Unknown settings")
        return cls(**data)

    def to_dict(self):
        return asdict(self)
