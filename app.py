"""Streamlit UI for Stark, the two-tower book recommender."""

import html
import uuid

import streamlit as st

from stark.stark import Stark
from stark.stars import stars_html

GENRES = ["Romance", "Science Fiction & Fantasy",
          "Mystery, Thriller & Suspense", "Biographies & Memoirs"]
SLATE_N = 12
TOP_K = 10


@st.cache_resource
def _stark() -> Stark:
    return Stark.from_defaults()


def _session_id() -> str:
    if "sid" not in st.session_state:
        st.session_state.sid = str(uuid.uuid4())
    return st.session_state.sid


def main() -> None:
    st.title("Stark — where you find your books")
    stark = _stark()
    st.session_state.setdefault("liked", [])

    genres = st.multiselect("Pick a genre or two", GENRES, default=[GENRES[0]])
    if not genres:
        st.info("Choose at least one genre to start.")
        return

    # Onboarding: like a few books from the popular slate.
    st.subheader("Like a few books you know")
    for bid, title in stark.onboard(genres, SLATE_N):
        if st.checkbox(title, key=f"like-{bid}"):
            if bid not in st.session_state.liked:
                st.session_state.liked.append(bid)
                stark.feedback(_session_id(), bid, "like")
        elif bid in st.session_state.liked:
            st.session_state.liked.remove(bid)

    st.subheader("Recommended for you")
    liked = st.session_state.liked
    if not liked:
        recs = stark.popular(genres, TOP_K)                 # cold user: popularity-in-genre fallback
        why = {}
        st.caption("Popular picks (like a few books above for personalised results).")
    else:
        recs = stark.recommend(liked, genres, TOP_K)
        why = stark.why([r.book_id for r in recs], liked)

    for r in recs:
        # Title on the left; stars pushed to the far right of the row so every row's rating
        # column lines up vertically no matter how long the title is (flex:1 title + nowrap stars).
        st.markdown(
            '<div style="display:flex;align-items:center;gap:1rem;">'
            f'<span style="flex:1;font-weight:600;">{html.escape(r.title)}</span>'
            '<span style="white-space:nowrap;">'
            f'<span style="font-size:1.15rem;letter-spacing:2px;">{stars_html(r.predicted_rating)}</span>'
            f'<span style="color:#888;font-size:0.9rem;margin-left:0.45rem;">{r.predicted_rating:.1f}/5</span>'
            '</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        if r.book_id in why:
            st.caption(f"because you liked *{why[r.book_id]}*")
        c1, c2 = st.columns(2)
        if c1.button("Save", key=f"save-{r.book_id}"):
            stark.feedback(_session_id(), r.book_id, "save")
        if c2.button("More like this", key=f"more-{r.book_id}"):
            stark.feedback(_session_id(), r.book_id, "more_like_this")
            if r.book_id not in st.session_state.liked:
                st.session_state.liked.append(r.book_id)
            st.rerun()


if __name__ == "__main__":
    main()