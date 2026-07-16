from stark.twotower.text import item_text

def test_concatenates_title_genre_description_in_order():
    out = item_text("Dune", "Books > Science Fiction & Fantasy", "A desert planet epic.")
    assert out == "Dune. Books > Science Fiction & Fantasy. A desert planet epic."


def test_skips_missing_parts_and_keeps_order():
    # description missing -> title then genre_path only, no trailing separator
    assert item_text("Dune", "Books > Science Fiction & Fantasy", None) == \
        "Dune. Books > Science Fiction & Fantasy"
    # only title present
    assert item_text("Dune", None, None) == "Dune"


def test_blank_strings_treated_as_missing():
    assert item_text("", "  ", "Real desc") == "Real desc"


def test_all_missing_returns_empty_string():
    assert item_text(None, None, None) == ""