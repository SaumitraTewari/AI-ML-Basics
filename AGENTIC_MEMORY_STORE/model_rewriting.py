
from os import environ
import os
from database_creation import EMBEDDING_MODEL, DOCUMENT,read_docu_and_store,client,get_collection
import ollama
from pprint import pformat
import logging

MAX_TOOL_ROUNDS = 3
logging.basicConfig(format="%(message)s",filename='model.log',filemode='w',level=logging.INFO)

MODEL : str = environ.get('OLLAMA_MODEL','')



def rebuild_collection(file_name):
    try:
        client.delete_collection("falsedb")
    except Exception:
        pass
    read_docu_and_store(file_name)   # uses get_collection() internally

def check_file(file_name : str) -> str:

    return str(os.path.isfile(file_name))
        
 
def append_file(file_name :str  , write:str ) -> str:
    
    if os.path.isfile(file_name):
        with open(file_name,'a+',encoding="utf-8") as file:

            content = file.write(write)
        rebuild_collection(file_name)
    
    return f"Appended to {file_name}."

def change_file(file_name :str, original :str, changed :str) -> str:
  
    if os.path.isfile(file_name):
        with open(file_name, 'r' ,encoding="utf-8") as f:
            data = f.read()
        data = data.replace(original, changed)
        with open(file_name, 'w',encoding="utf-8") as f:
            f.write(data)
        rebuild_collection(file_name)
    
    return f"Replaced text in {file_name}."


TOOLS = [append_file, check_file, change_file]
TOOLS_KEY = {f.__name__: f for f in TOOLS}

def embed_query(query: str):
    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=query,
    )
    return list(response.embeddings)


def retrieve_chunk(query, n_res=3):
    falsedb = get_collection()
    res = falsedb.query(
        query_embeddings=embed_query(query),
        n_results=n_res
    )
    return res

def run_tool_call(tc) -> str:
    """Execute one tool call from the model and return its result as a string."""
    name = tc.function.name
    args = tc.function.arguments
    func = TOOLS_KEY.get(name)
    if func is None:
        return f"Error: unknown tool '{name}'."
    print(f"Calling {name} with arguments {args}")
    try:
        return str(func(**args))
    except Exception as e:  # report the failure back to the model
        return f"Error while running {name}: {e}"
    

def generate_answer(query, context_chunks,dist):
    
    context = "\n\n---\n\n".join(context_chunks)


    base_prompt = (
    "You are a helpful assistant that answers questions based on the provided context. "
    
    "Do not make up info. "
    )
    
    best_dist =dist[0][0]
    THRESHOLD = 0.62


    if best_dist <= THRESHOLD:
       
        system_prompt = base_prompt + (
        "The context contains a relevant match for the question. "
        "Use multiple context together if you have to "
        "Answer using the most relevant part of the context. "
        "Do not say the context is insufficient. "
        "If the information is told to be wrong in later "
        "prompts change the file from where you are getting "
        f"info from  which is {DOCUMENT}"
        )
    else:
       
        system_prompt = base_prompt + (
        "When asked about info not in the database , "
        "just use your own model to search for the answer and not depend on the matches. "
        "If the context or your own model does not contain enough information to answer, say so clearly. "
        "If the information is told to be wrong in later "
        "prompts change the file from where you are getting "
        f"info from  which is {DOCUMENT}"
        )
    
    messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ]
    
    response = None
    for _ in range(MAX_TOOL_ROUNDS + 1):
        response = ollama.chat(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            options={"temperature": 0.5, "num_ctx": 8192},
            think= True
        )
        messages.append(response.message)

        if response.message.thinking:
            print("Thinking:", response.message.thinking)

        
        if not response.message.tool_calls:
            break

      
        for tc in response.message.tool_calls:
            result = run_tool_call(tc)
            print(f"Result: {result}")
            messages.append({"role": "tool", "tool_name": tc.function.name, "content": result})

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
        idx = results['ids'][0]

        logging.info(pformat(results))
        answer = generate_answer(query, context_chunks,results['distances'])
        print(answer)
if __name__ == "__main__":

    if get_collection().count() == 0 :
        read_docu_and_store(DOCUMENT)

    chat()  
    

