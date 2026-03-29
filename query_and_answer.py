# query_and_answer.py

import faiss
import numpy as np
from InstructorEmbedding import INSTRUCTOR
from ollama import Client

def query_and_answer(query, k=3):
    # Load saved artifacts
    index = faiss.read_index("index.faiss")
    text_chunks = np.load("text_chunks.npy", allow_pickle=True)
    with open("instruction.txt", "r", encoding="utf-8") as f:
        instruction = f.read()

    # Load model for query encoding
    model = INSTRUCTOR('hkunlp/instructor-large', device='cpu')

    # Encode the query
    query_emb = model.encode([[instruction, query]])[0]

    # Search FAISS index
    D, I = index.search(np.array([query_emb]).astype('float32'), k)

    retrieved_chunks = [text_chunks[i] for i in I[0]]
    context = "\n\n".join(retrieved_chunks)

    # Use Ollama to generate the answer
    client = Client()
    prompt = f"""Answer the question using the context below:
---
{context}
---
Question: {query}
Answer:"""

    response = client.chat(
        model='deepseek-r1',
        messages=[{"role": "user", "content": prompt}]
    )

    print(response['message']['content'])

if __name__ == "__main__":
    user_query = "تفسير واللذين هم لفروجهم حافظون"
    query_and_answer(user_query)
