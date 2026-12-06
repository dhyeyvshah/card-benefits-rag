"""Check that Python can talk to the local Ollama model."""
import time
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")  # key is ignored

start = time.time()
response = client.chat.completions.create(
    model="qwen3:8b",
    messages=[
        {"role": "system", "content": "You answer briefly. /no_think"},
        {"role": "user", "content": "In one sentence, what is trip delay insurance?"},
    ],
    temperature=0,
)
print(response.choices[0].message.content)
print(f"\n({time.time() - start:.1f} seconds)")