from helper import ask_from_docs
from langchain_community.document_loaders import WebBaseLoader

web_loader = WebBaseLoader("https://docs.langchain.com/")
docs = web_loader.load()

question = "What is LangChain?"

answer = ask_from_docs(docs, question)

print(answer)
