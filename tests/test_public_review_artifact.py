from __future__ import annotations

import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DOCS = (
    REPO_ROOT / "README.md",
    REPO_ROOT / "IAB_REPRODUCIBILITY.md",
    REPO_ROOT / "UPSTREAM_PROVENANCE.md",
)
RESULTS_ROOT = REPO_ROOT / "results" / "iab_2026"


def public_text() -> str:
    paths = list(PUBLIC_DOCS) + sorted(RESULTS_ROOT.rglob("*.json")) + sorted(
        RESULTS_ROOT.rglob("*.md")
    )
    return "\n".join(path.read_text(encoding="utf-8") for path in paths)


def test_public_review_material_has_no_identifying_revision_or_local_path():
    rendered = public_text()
    assert not re.search(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])", rendered)
    assert "/Users/" not in rendered
    assert "/home/" not in rendered
    assert "git_commit_sha" not in rendered
    assert '"source_commit"' not in rendered


def test_public_review_material_has_no_obvious_credentials_or_host_addresses():
    rendered = public_text()
    assert "BEGIN OPENSSH PRIVATE KEY" not in rendered
    assert "AKIA" not in rendered
    assert not re.search(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)", rendered)
