"""Web app: pick your cards, ask a question, see the verdict, the checks and the sources.

Run from the repo root:  uv run streamlit run src/card_benefits_rag/app.py
"""

import streamlit as st

from card_benefits_rag.answer import MODEL, answer_question
from card_benefits_rag.cards import load_cards
from card_benefits_rag.embed import load_model
from card_benefits_rag.search import load_index

VERDICTS = {
    "covered": ("Covered", "green"),
    "not_covered": ("Not covered", "red"),
    "depends": ("Depends", "orange"),
    "not_in_documents": ("Not in the benefit guides", "gray"),
}
MET_ICONS = {"yes": "✅", "no": "❌", "unknown": "❔"}
EXAMPLES = [
    "My flight was delayed 7 hours and I paid for it with my card. Am I covered for my hotel?",
    "My phone screen cracked 2 months after I bought it. Is it covered?",
    "Which of my cards is best for renting a car abroad?",
]


def md(text: str) -> str:
    """Escape '$' so Streamlit doesn't read "$500 ... $1,000" as a math formula."""
    return text.replace("$", "\\$")


@st.cache_resource(show_spinner="Loading the search index...")
def warm_up() -> dict[str, dict]:
    """Load the embedding model and index once, so the first question isn't slow."""
    load_model()
    _, chunks = load_index()
    return {c["chunk_id"]: c for c in chunks}


def show_sources(cited: list[str], chunks_by_id: dict[str, dict], cards: dict) -> None:
    st.subheader("Sources")
    if not cited:
        st.caption("The model didn't cite any passages.")
    for chunk_id in dict.fromkeys(cited):  # keep order, drop repeats
        c = chunks_by_id[chunk_id]
        pages = (f"page {c['page_start']}" if c["page_start"] == c["page_end"]
                 else f"pages {c['page_start']}-{c['page_end']}")
        name = cards.get(c["card"], {}).get("name", c["card"])
        with st.expander(f"{name} · {c['benefit']} · {pages} · part {c['chunk_index'] + 1}"):
            text = c["text"].split("\n", 1)[-1]  # drop the "Card | Benefit" header line
            st.markdown(md(text))
            st.caption(f"{c['source_file']} (version {c['version']})")


def main() -> None:
    st.set_page_config(page_title="Card Benefits Assistant", page_icon="💳")
    st.title("💳 Card Benefits Assistant")
    st.caption("Ask what your credit cards' protections cover: trip delay, purchase "
               "protection, car rental and more. Answers come only from the issuers' "
               "benefit guides, with sources. Not legal or financial advice: check "
               "your guide before you file a claim.")

    cards = load_cards()
    chunks_by_id = warm_up()

    chosen = st.multiselect("Your cards", options=list(cards),
                            format_func=lambda slug: cards[slug]["name"],
                            default=list(cards))
    example = st.selectbox("Try an example", ["(write your own)"] + EXAMPLES)
    question = st.text_area("Your question",
                            value="" if example == "(write your own)" else example,
                            height=100)

    if not st.button("Ask", type="primary", disabled=not (question.strip() and chosen)):
        return

    with st.spinner("Reading your benefit guides..."):
        result = answer_question(question.strip(), cards=chosen)

    if result["error"]:
        st.error("Sorry, something went wrong getting an answer. Please try again.")
        with st.expander("Details"):
            st.code(result["error"])
        return

    a = result["answer"]
    label, color = VERDICTS[a["verdict"]]
    st.markdown(f"### :{color}[{label}]")
    st.markdown(md(a["answer"]))

    if a.get("checks"):  # prompt v3 only
        st.subheader("Requirements checked")
        for c in a["checks"]:
            st.markdown(md(f"{MET_ICONS[c['met']]} **{c['requirement']}**  \n"
                           f"&nbsp;&nbsp;&nbsp;&nbsp;You said: {c['user_situation']}"))

    if a["conditions"]:
        st.subheader("Conditions")
        for c in a["conditions"]:
            st.markdown(md(f"- {c}"))

    show_sources(result["cited_chunks"], chunks_by_id, cards)
    st.caption(f"{MODEL} · {result['seconds']} s")


main()