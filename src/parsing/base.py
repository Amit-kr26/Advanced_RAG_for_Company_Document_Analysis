from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class Parser(Protocol):
    name: str

    def parse(self, input_paths: Sequence[Path], output_dir: Path) -> list[Path]: ...
