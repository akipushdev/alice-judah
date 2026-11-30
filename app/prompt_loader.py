"""Prompt-as-Code loader with YAML Frontmatter validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


@dataclass(frozen=True)
class PromptTemplate:
    id: str
    version: str
    description: str
    output_schema: str
    variables: list[str]
    body: str

    def render(self, **kwargs: Any) -> str:
        missing = [v for v in self.variables if v not in kwargs]
        if missing:
            raise ValueError(f"Missing prompt variables for {self.id}@{self.version}: {missing}")
        text = self.body
        for key, value in kwargs.items():
            text = text.replace(f"{{{{{key}}}}}", str(value))
        return text


def load_prompt(prompt_id: str, version: str = "v2", prompts_dir: Path = PROMPTS_DIR) -> PromptTemplate:
    path = prompts_dir / prompt_id / f"{version}.md"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---\n"):
        raise ValueError(f"Prompt {path} must start with YAML frontmatter '---'")
    _, fm_raw, body = raw.split("---\n", 2)
    meta = yaml.safe_load(fm_raw) or {}
    return PromptTemplate(
        id=str(meta["id"]),
        version=str(meta["version"]),
        description=str(meta.get("description", "")),
        output_schema=str(meta.get("output_schema", "")),
        variables=list(meta.get("variables") or []),
        body=body.strip(),
    )
