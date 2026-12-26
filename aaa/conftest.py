"""The study-note PDFs are licensed material and are not in the repository. Tests that need them
are skipped when they are absent; everything else runs on the public policy document alone."""
from pathlib import Path

import pytest

NOTES = Path(__file__).resolve().parent.parent / "knowledge_sources"
HAVE_NOTES = all((NOTES / f"{name}.pdf").exists() for name in ("R90", "R92", "R97", "R99"))
NEEDS_NOTES = ("test_all_sources_loaded", "test_standard_tag_and_citation_fields", "test_paraphrased_floor")


def pytest_collection_modifyitems(config, items):
    if HAVE_NOTES:
        return
    skip = pytest.mark.skip(reason="study-note PDFs not installed")
    for item in items:
        if "test_knowledge.py" in item.nodeid and (item.name.startswith(NEEDS_NOTES) or "-R9" in item.nodeid):
            item.add_marker(skip)
