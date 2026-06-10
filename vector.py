# This script is to vectorize the provided resume and store it in a vectorDB locally and I want to perform this operation once.

# STEPS
# 1. Import necessary dependencies
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
# import io
import PyPDF2
# 2.Fetch and load the file
fileLocation="Adeleye Oreoluwa Resume pro.pdf"

# 3. declare the vector db loaction and the embedding function.
embedding=OllamaEmbeddings(model="mxbai-embed-large:latest")
db_location="./chromaDB"
# 4.check if db exists
db_exist= os.path.exists(db_location)

# 5. initiate and declare the vectorizer model 
vector_store=Chroma(
    collection_name="resume_data",
    persist_directory=db_location,
    embedding_function=embedding

)
# 6. if DB doesn't exist, Generate the document and break it into chunks if necessary
if not db_exist:
    pdfReader=PyPDF2.PdfReader(fileLocation)
    resumeContent=""
    for page in pdfReader.pages:
        resumeContent+=page.extract_text()+"\n"

    # Split the resume content
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks=text_splitter.split_text(resumeContent)
    # 7. Proceed to vectorize the document with chroma
    vector_store.add_texts(chunks)



# 8. write a retriever function to retrieve the relevant information from teh db
retriever= vector_store.as_retriever(search_kwargs={"k":3})
