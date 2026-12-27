from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))


class PrimitiveLibrary:
    """Loads a compiled `_ca_primitives.py` module + `primitive_index.json` and retrieves
    adapter-aware, unit-tested verification primitives for the Contract Compiler."""

    def __init__(self, lib_dir: Optional[Path] = None):
        self.lib_dir = Path(lib_dir) if lib_dir is not None else self._discover_default_dir()
        self.module_path = self.lib_dir / "_ca_primitives.py"
        self.index_path = self.lib_dir / "primitive_index.json"
        self.primitives: List[Dict] = []
        if self.index_path.is_file():
            try:
                data = json.loads(self.index_path.read_text(encoding="utf-8"))
                self.primitives = data.get("primitives", []) if isinstance(data, dict) else list(data)
            except Exception:
                self.primitives = []

    @staticmethod
    def _discover_default_dir() -> Path:
        return Path(__file__).resolve().parent

    @property
    def available(self) -> bool:
        return self.module_path.is_file() and bool(self.primitives)

    def retrieve_primitives_prompt(
        self,
        query_text: str,
        top_k: int = 7,
        adapter_tags: Optional[Iterable[str]] = None,
    ) -> str:
        if not self.available:
            return ""
        q_toks = _tokenize(query_text)
        a_toks = {t.lower() for t in (adapter_tags or ())}
        scored = []
        for p in self.primitives:
            tags = {t.lower() for t in (p.get("tags") or p.get("domain_tags") or [])}
            doc = p.get("docstring") or p.get("description") or ""
            name_toks = _tokenize(p.get("name", "") + " " + doc)
            score = 3.5 * len(a_toks & tags) + 2.0 * len(q_toks & tags) + 1.0 * len(q_toks & name_toks)
            if "universal" in tags or p.get("name") in (
                "ContractReport",
                "ast_check_script",
                "check_png_nonblank",
            ):
                score += 2.5
            scored.append((score, p))
        scored.sort(key=lambda x: (-x[0], x[1].get("name", "")))
        chosen = [p for _, p in scored[:top_k]]
        lines = [
            "REUSABLE VERIFIED PRIMITIVE LIBRARY (`_ca_primitives.py` is pre-mounted in `.`, import via `import _ca_primitives as cap`):",
            "Prefer calling these unit-tested primitives to keep `verify_contract.py` concise (30–75 lines) and bug-free:",
        ]
        for p in chosen:
            sig = p.get("signature", p.get("name", "") + "(...)")
            if not sig.startswith(p.get("name", "")):
                sig = f"{p.get('name', '')}{sig}"
            doc = p.get("docstring") or p.get("description") or ""
            lines.append(f"  - `cap.{sig}` — {doc}")
        return "\n".join(lines)
