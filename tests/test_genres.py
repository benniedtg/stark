from stark.genres import genre_of

def test_matches_top_level_genre_from_list():
    assert genre_of(["Books", "Romance", "Contemporary"]) == "Romance"


def test_matches_from_joined_string():
    assert genre_of("Books > Science Fiction & Fantasy > Fantasy") == "Science Fiction & Fantasy"


def test_first_configured_genre_wins_on_multi_match():
    # A book tagged both Romance and Mystery -> deterministic: earliest in GENRES order.
    assert genre_of(["Books", "Mystery, Thriller & Suspense", "Romance"]) == "Romance"


def test_no_match_returns_none():
    assert genre_of(["Books", "Cookbooks, Food & Wine"]) is None


def test_literature_and_fiction_is_not_a_bucket():
    # Explicitly excluded umbrella genre.
    assert genre_of(["Books", "Literature & Fiction"]) is None


def test_handles_empty_and_none():
    assert genre_of([]) is None
    assert genre_of(None) is None


def test_substring_does_not_falsely_match_genre():
    # Segment equality, not substring: "Romance Languages" must NOT bucket into "Romance".
    assert genre_of(["Books", "Reference", "Foreign Language Study", "Romance Languages"]) is None
    assert genre_of("Books > Reference > Romance Languages") is None