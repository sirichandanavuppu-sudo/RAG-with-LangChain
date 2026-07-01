from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


llm = ChatOllama(
    model="qwen3:4b",
    temperature=0.3
)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def ask_from_docs(docs, question):
    print("A. Splitting")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(docs)

    print("Chunks:", len(chunks))

    print("B. Creating FAISS")

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    print("C. Creating Retriever")

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    print("D. Retrieving")

    relevant_docs = retriever.invoke(question)

    print("E. Building Context")

    context = "\n".join(
        [doc.page_content for doc in relevant_docs]
    )

    print("F. Creating Chain")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant for question-answering tasks."),
        ("human", "Context: {context}\n\nQuestion: {question}\n\nAnswer:")
    ])
    chain = prompt | llm | StrOutputParser()

    print("G. Calling Qwen")

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    print("H. Got Answer")

    return answer
