"""Validated configuration for SylSeg offline inference."""
from dataclasses import dataclass, fields
from pathlib import Path
import math
import yaml

@dataclass(frozen=True)
class OfflineConfig:
    model_version: str | None = None
    checkpoint: str | None = None
    local_files_only: bool = False
    device: str = 'auto'
    cpu_threads: int | None = None
    onset_threshold: float = 0.5
    offset_threshold: float = 0.5
    merge_distance_ms: float = 20.0

    def __post_init__(self):
        for name in ('model_version', 'checkpoint'):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f'{name} must be a nonempty string or null')
        if type(self.local_files_only) is not bool:
            raise ValueError('local_files_only must be boolean')
        if self.device not in ('auto', 'cpu', 'cuda', 'mps'):
            raise ValueError('device must be auto, cpu, cuda or mps')
        if self.cpu_threads is not None and (type(self.cpu_threads) is not int or self.cpu_threads < 1):
            raise ValueError('cpu_threads must be a positive integer or null')
        for name in ('onset_threshold', 'offset_threshold', 'merge_distance_ms'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (name != 'merge_distance_ms' and value > 1):
                raise ValueError(f'Invalid {name}: {value!r}')

    @classmethod
    def from_yaml(cls, path):
        with Path(path).open(encoding='utf-8') as stream:
            data = yaml.safe_load(stream)
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError('Offline YAML must contain a mapping')
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'Unknown offline settings: {unknown}')
        return cls(**data)
