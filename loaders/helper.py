from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DEFAULT_LLM_MODEL = "qwen3:4b"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_RETRIEVAL_K = 3


def split_documents(docs, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)


def build_context(relevant_docs):
    return "\n".join(doc.page_content for doc in relevant_docs)


def _default_llm():
    from langchain_ollama import ChatOllama

    return ChatOllama(model=DEFAULT_LLM_MODEL, temperature=0.3)


def _default_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=DEFAULT_EMBEDDING_MODEL)


def ask_from_docs(docs, question, llm=None, embeddings=None):
    llm = llm if llm is not None else _default_llm()
    embeddings = embeddings if embeddings is not None else _default_embeddings()

    print("A. Splitting")
    chunks = split_documents(docs)
    print("Chunks:", len(chunks))

    print("B. Creating FAISS")
    vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)

    print("C. Creating Retriever")
    retriever = vectorstore.as_retriever(search_kwargs={"k": DEFAULT_RETRIEVAL_K})

    print("D. Retrieving")
    relevant_docs = retriever.invoke(question)

    print("E. Building Context")
    context = build_context(relevant_docs)

    print("F. Creating Chain")
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a helpful assistant for question-answering tasks."),
            ("human", "Context: {context}\n\nQuestion: {question}\n\nAnswer:"),
        ]
    )
    chain = prompt | llm | StrOutputParser()

    print("G. Calling Qwen")
    answer = chain.invoke({"context": context, "question": question})

    print("H. Got Answer")
    return answer
