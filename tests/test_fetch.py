import pytest

from mlbb import fetch

INFOBOX = "{{Infobox league\n|name=%s\n|liquipediatier=2\n|edate=%s\n}}"


@pytest.fixture
def pages(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "PAGES", tmp_path)

    def add(title, text):
        fetch.page_path(title).write_text(text, encoding="utf-8")

    add("MPL/X", "")  # a series page, not a tournament
    add("MPL/X/Season 1", INFOBOX % ("Season 1", "2025-06-01"))
    add("MPL/X/Season 1/Playoffs", "{{Map}}")
    add("MPL/X/Season 1/Qualifier", INFOBOX % ("Qualifier", ""))
    return add


def test_subpage_uses_parent_tournament(pages):
    assert fetch.tournaments_of("MPL/X/Season 1/Playoffs") == ["MPL/X/Season 1"]


def test_qualifier_is_its_own_tournament_but_inherits_date(pages):
    roots = fetch.tournaments_of("MPL/X/Season 1/Qualifier")
    assert roots == ["MPL/X/Season 1/Qualifier", "MPL/X/Season 1"]
    assert fetch.inherited_date(roots, "edate") == "2025-06-01"


def test_only_new_or_unfinished_pages_are_fetched(pages):
    pages("Live", INFOBOX % ("Live", "2999-01-01"))
    assert fetch.needs_fetch("Live")
    assert fetch.needs_fetch("Belum Ada")
    assert not fetch.needs_fetch("MPL/X")
    assert not fetch.needs_fetch("MPL/X/Season 1/Playoffs")
