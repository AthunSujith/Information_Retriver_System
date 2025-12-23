from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel
import os

class AnswerSchema(BaseModel):
    answer: str
    grounded: bool  # True if fully supported by context
    explain: str

parser = PydanticOutputParser(pydantic_object=AnswerSchema)




def doc_saver(pdf_files):
    ## used to get the docummnet and save it to a folder name document
    upload_folder=r"C:\Users\athun\End-End-Gen-AI-Project\Information_Retrival_System\document"
    
    os.makedirs(upload_folder, exist_ok=True)

    for pdf in pdf_files:
        if pdf.size == 0:
            continue  # skip empty uploads

        file_path = os.path.join(upload_folder, pdf.name)
        with open(file_path, "wb") as f:
            f.write(pdf.getbuffer())
            
    
def doc_loader():
    
    directory=r"C:\Users\athun\End-End-Gen-AI-Project\Information_Retrival_System\document"
    
    for filename in os.listdir(directory):
        path = os.path.join(directory, filename)
        if os.path.isfile(path) and os.path.getsize(path) == 0:
            os.remove(path)

    loader = PyPDFDirectoryLoader(directory)
    return list(loader.load())


def text_chunking():
    
    doc = doc_loader()
    text_splitter = RecursiveCharacterTextSplitter( chunk_size = 1000, chunk_overlap = 200 )
    
    text=text_splitter.split_documents(doc)
    return text

def build_vector_store():
   
    chunks = text_chunking()

    embeddings = OllamaEmbeddings(model="bge-m3:latest")
    return FAISS.from_documents(chunks, embeddings)


    

def semantic_search(vector_store, query, k=3):
    return vector_store.similarity_search(query, k=k)


def search_chain(vector_store, text):
    docs = semantic_search(vector_store, text)
    context = "\n".join(doc.page_content for doc in docs)

    prompt = ChatPromptTemplate.from_template("""
You are a fact-extraction system.

You MUST return a JSON object that EXACTLY matches the schema below.
Do NOT return the schema itself.
Do NOT add explanations.
Do NOT add extra keys.
Return ONLY valid JSON.

Context:
{context}

Question:
{text}

JSON schema:
{format_instructions}
""")

    prompt = prompt.partial(
        format_instructions=parser.get_format_instructions()
    )

    llm = ChatOllama(
        model="llama3.2:3b",
        temperature=0
    )

    chain = prompt | llm | parser

    return chain.invoke({
        "context": context,
        "text": text
    })

    
    

    
    


    