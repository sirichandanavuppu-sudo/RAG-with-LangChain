from pathlib import Path

from helper import ask_from_docs
from langchain_community.document_loaders import TextLoader

NEWS_FILE = Path(__file__).parent / "today_news.txt"

loader = TextLoader(str(NEWS_FILE), encoding="utf-8")
docs = loader.load()
# print(len(docs))
# print(docs[0].page_content)
# print(docs[0].metadata)

question = "What is the news about?"

answer = ask_from_docs(docs, question)
print(answer)
