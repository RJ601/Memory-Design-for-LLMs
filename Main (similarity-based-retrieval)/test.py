import ollama
r = ollama.chat(model="qwen2.5:3b",
                messages=[{"role": "user", "content": "hi"}],
                options={"num_ctx": 16384, "num_predict": 50})
print(r["message"]["content"])