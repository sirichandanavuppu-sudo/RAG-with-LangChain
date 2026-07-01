from langchain_community.document_loaders import TextLoader
from helper import ask_from_docs

loader = TextLoader("C:\\Sample Projects\\AI\\RAG without AI help\\loaders\\today_news.txt", encoding="utf-8")
docs = loader.load()
# print(len(docs))
# print(docs[0].page_content)
# print(docs[0].metadata)

question = "What is the news about?"

answer = ask_from_docs(docs, question)
print(answer)

