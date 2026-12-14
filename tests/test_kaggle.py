"""The Kaggle script is standalone: its copies of the split functions must not drift."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _functions(path: Path) -> dict[str, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)}


@pytest.mark.parametrize(
    ("name", "module"),
    [("normalize_text", "text.py"), ("doc_id", "text.py"), ("is_val_passage", "splits.py")],
)
def test_kaggle_copy_is_identical(name: str, module: str) -> None:
    kaggle = _functions(ROOT / "kaggle" / "finetune_e5_sujet.py")
    assert kaggle[name] == _functions(ROOT / "src" / "fa" / "data" / module)[name]
