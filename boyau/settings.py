import re
from dataclasses import asdict, dataclass

from .presets import PRESETS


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
    mobile_scale: float = 0.5
    webp_quality: int = 82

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
