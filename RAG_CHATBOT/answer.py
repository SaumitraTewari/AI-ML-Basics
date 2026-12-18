import ollama
from chatbot import penguindb

def embed_query(query: str):
    response = ollama.embed(
        model="embeddinggemma-2",
        input=f"task: search result | query: {query}",
    )
    return list(response.embeddings)


def retrieve_chunk(query, n_res=3):
    res = penguindb.query(
        query_embeddings=embed_query(query),
        n_results=n_res
    )
    return res



def generate_answer(query, context_chunks):
    
    context = "\n\n---\n\n".join(context_chunks)

    response = ollama.chat(
        model="gemma",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant that answers questions based on "
                    "the provided context. If the context does not contain enough "
                    "information to answer the question, say so clearly. "
                    "Do not make up information."
                ),
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ],
        options={"temperature": 0.2},
    )

    return response.message.content

def chat():
    """Run the interactive chat loop."""
    print("RAG Chatbot Ready! Ask questions about your documents.")
    print("Type 'quit' to exit.\n")

    while True:
        query = input("You: ").strip()
        if query.lower() == "quit":
            print("Goodbye!")
            break
        if not query:
            continue

        results = retrieve_chunk(query)
        context_chunks = results["documents"][0]  

        answer = generate_answer(query, context_chunks)
        print(f"\nAssistant: {answer}\n \n {context_chunks}")


if __name__ == "__main__":
    chat()