from helper import ask_from_docs
from langchain_community.document_loaders import PyPDFLoader

print("1. Creating loader")

loader = PyPDFLoader(r"loaders\Siri Chandana_Resume.pdf")

print("2. Loading PDF")

docs = loader.load()

print("3. PDF loaded")

question = "What are the skills mentioned in the resume?"

print("4. Asking RAG")

answer = ask_from_docs(docs, question)

print("5. Got answer")

print(answer)
