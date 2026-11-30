from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


DATA_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json", ".png", ".jpg", ".jpeg", ".pdf"}
REFERENCE_EXTENSIONS = {".md", ".txt", ".pdf", ".bib"}


@dataclass
class AttachmentBuffer:
    paths: list[Path] = field(default_factory=list)

    def attach(self, path: Path | str) -> None:
        resolved = Path(path)
        if resolved not in self.paths:
            self.paths.append(resolved)