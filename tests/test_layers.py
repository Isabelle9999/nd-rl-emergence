"""the package imports, and the logic core imports nothing else from the package"""

import re
from pathlib import Path

import nd_sandbox

OTHER = re.compile(
    r"^\s*(?:(?:from|import)\s+nd_sandbox\.(?:data|model|rl|eval)\b"
    r"|from\s+nd_sandbox\s+import\s+[^\n]*\b(?:data|model|rl|eval)\b)",
    re.M,
)


def test_version():
    assert nd_sandbox.__version__ == "0.0.1"


def test_logic_imports_nothing_else():
    for p in Path("nd_sandbox/logic").rglob("*.py"):
        assert not OTHER.search(p.read_text(encoding="utf-8")), p
