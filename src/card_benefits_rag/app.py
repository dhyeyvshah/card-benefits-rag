"""Web page: pick your cards, ask a question, see the verdict, the checks and the sources.

The page only handles display; all the work happens in the API (api.py), which it
calls over HTTP. Start the API first, then the page, from the repo root:
  uv run uvicorn card_benefits_rag.api:app --port 8000
  uv run streamlit run src/card_benefits_rag/app.py

API_URL (default http://localhost:8000) says where the API is.
"""

import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
TIMEOUT_SECONDS = 330   # a little longer than the API's own LLM timeout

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


@st.cache_data(ttl=3600)
def get_cards() -> dict[str, str]:
    """Card slug -> display name, from the API."""
    response = httpx.get(f"{API_URL}/cards", timeout=30)
    response.raise_for_status()
    return {c["card"]: c["name"] for c in response.json()}


def ask(question: str, cards: list[str]) -> dict:
    response = httpx.post(f"{API_URL}/ask", json={"question": question, "cards": cards},
                          timeout=TIMEOUT_SECONDS)
    if response.status_code != 200:
        raise RuntimeError(response.json().get("detail", response.text))
    return response.json()


def show_answer(r: dict) -> None:
    label, color = VERDICTS[r["verdict"]]
    st.markdown(f"### :{color}[{label}]")
    st.markdown(md(r["answer"]))

    if r["checks"]:
        st.subheader("Requirements checked")
        for c in r["checks"]:
            st.markdown(md(f"{MET_ICONS[c['met']]} **{c['requirement']}**  \n"
                           f"&nbsp;&nbsp;&nbsp;&nbsp;You said: {c['user_situation']}"))

    if r["conditions"]:
        st.subheader("Conditions")
        for c in r["conditions"]:
            st.markdown(md(f"- {c}"))

    st.subheader("Sources")
    if not r["sources"]:
        st.caption("The model didn't cite any passages.")
    for s in r["sources"]:
        pages = (f"page {s['page_start']}" if s["page_start"] == s["page_end"]
                 else f"pages {s['page_start']}-{s['page_end']}")
        with st.expander(f"{s['card_name']} · {s['benefit']} · {pages}"):
            st.markdown(md(s["text"]))
            st.caption(f"{s['source_file']} (version {s['version']})")

    st.caption(f"{r['model']} · {r['seconds']} s")


def main() -> None:
    st.set_page_config(page_title="Card Benefits Assistant", page_icon="💳")
    st.title("💳 Card Benefits Assistant")
    st.caption("Ask what your credit cards' protections cover: trip delay, purchase "
               "protection, car rental and more. Answers come only from the issuers' "
               "benefit guides, with sources. Not legal or financial advice: check "
               "your guide before you file a claim.")

    try:
        cards = get_cards()
    except httpx.HTTPError:
        st.error(f"Can't reach the API at {API_URL}. Is it running?")
        return

    chosen = st.multiselect("Your cards", options=list(cards),
                            format_func=lambda slug: cards[slug], default=list(cards))
    example = st.selectbox("Try an example", ["(write your own)"] + EXAMPLES)
    question = st.text_area("Your question",
                            value="" if example == "(write your own)" else example,
                            height=100)

    if not st.button("Ask", type="primary", disabled=not (question.strip() and chosen)):
        return

    with st.spinner("Reading your benefit guides..."):
        try:
            result = ask(question.strip(), chosen)
        except (httpx.HTTPError, RuntimeError) as e:
            st.error("Sorry, something went wrong getting an answer. Please try again.")
            with st.expander("Details"):
                st.code(str(e))
            return
    show_answer(result)


main()