"""Show exactly what the model returns for Q05."""
from card_benefits_rag.answer import MODEL, MAX_TOKENS, Answer, build_messages, get_client
from card_benefits_rag.search import search

q = "What is the maximum Lost Luggage Reimbursement on Sapphire Preferred?"
cards = ["sapphire-preferred"]
chunks = search(q, k=5, cards=cards)

for use_schema in (True, False):
    kwargs = dict(model=MODEL, messages=build_messages(q, chunks, cards),
              temperature=0, max_tokens=MAX_TOKENS, reasoning_effort="none")
    if use_schema:
        kwargs["response_format"] = {"type": "json_schema",
            "json_schema": {"name": "answer", "schema": Answer.model_json_schema()}}
    r = get_client().chat.completions.create(**kwargs)
    msg = r.choices[0].message
    reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or ""
    print(f"\n===== schema={use_schema} =====")
    print("finish_reason:", r.choices[0].finish_reason)
    print("tokens used:", r.usage.completion_tokens if r.usage else "?")
    print("content length:", len(msg.content or ""), "| reasoning length:", len(reasoning))
    print("content start:", repr((msg.content or "")[:300]))
    print("reasoning start:", repr(reasoning[:300]))