from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings,ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
out = StrOutputParser()
loader = PyPDFLoader(r"C:\Users\Edin\Downloads\TOC Unit-1 to 5 (1).pdf")
document = loader.load()
text_split = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 50
)
embedding = OllamaEmbeddings(model="nomic-embed-text")
chunk = text_split.split_documents(document)
vector_db = Chroma.from_documents(
     documents=chunk,
     embedding=embedding,
     persist_directory=r"vector_K.db"
)
retriver = vector_db.as_retriever(search_kwargs = {'k' : 6})
llm = ChatOllama(model="llama3.2")
prompt = ChatPromptTemplate.from_template("""
You are an extraction system.

Use ONLY the context to answer.

If the question asks for:
- "types", "list", or "kinds": list ALL items mentioned in the context
- a definition: give the definition

Context:
{context}

Question:
{question}

Rules:
- Do NOT add outside information
- Do NOT remove items present in the context
- Output a complete answer
""")
while True : 
    question = input("Enter the question from the pdf or type quit to quit :  ")
    if question.lower() == 'quit' :
        print("Good Bye")
        break
    docs = retriver.invoke(question)

    context = "\n\n".join(dict.fromkeys(doc.page_content for doc in docs))

    chain = prompt|llm|out
    context = (
    context.replace("§", "\n")
           .replace("Ø", "-")
)



    print("\n=== CONTEXT SENT TO LLM ===\n")
    print(context)
    res = chain.invoke({'context' : context,'question' : question})
    print(f" AI response : \n {res} ")