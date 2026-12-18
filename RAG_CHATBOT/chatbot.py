import ollama
import chromadb
import os

client = chromadb.PersistentClient('./chroma_db')
penguindb = client.get_or_create_collection("penguin_db")

def gen_chunks(text:str ,chunk_size:int = 200 , overlap:int = 50) -> list[str]:

    start = 0
    end = len(text)
    chunks = []
    if text.strip() == '':
        raise ValueError("The document is empty or contains only whitespace.")
    while start < end:
        chunk = text[start:start+chunk_size]
        chunks.append(chunk)
        start = start + chunk_size - overlap 
    return chunks

def embed_chunks(text:list[str]):

    response = ollama.embed(model='embeddinggemma-2',input=text)

    return list(response.embeddings)


def read_docu_and_store(file_name : str):
    
    with open(file_name,'r',encoding='utf-8') as file :

        text = file.read()

        text_chunk = gen_chunks(text)

        emb_chunk = embed_chunks(text_chunk)


        penguindb.add(
                ids =[f"{os.path.basename(file_name)}_chunk_{i}" for i in range(len(text_chunk))],
                embeddings= emb_chunk,
                documents= text_chunk,
                metadatas=[{"source": file_name, "chunk_index": i} for i in range(len(text_chunk))]
            )
        
read_docu_and_store('penguin_para.txt')



        



        
        
        


