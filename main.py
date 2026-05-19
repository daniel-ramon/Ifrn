import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import TextLoader

# Configurar API Key
os.environ["OPENAI_API_KEY"] = "SUA_API_KEY_AQUI"

# Carregar documento
loader = TextLoader("data.txt", encoding="utf-8")
documents = loader.load()

# Split de texto
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=50
)

docs = splitter.split_documents(documents)

# Embeddings
embeddings = OpenAIEmbeddings()

# Vector DB FAISS
vectorstore = FAISS.from_documents(docs, embeddings)

# LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# RetrievalQA
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever()
)

print("Sistema pronto! Digite suas perguntas (ou 'sair')")

while True:
    query = input("Pergunta: ")
    if query.lower() in ["sair", "exit", "quit"]:
        break

    resposta = qa.run(query)
    print("\nResposta:", resposta, "\n")
