from langchain_text_splitters import CharacterTextSplitter


def test_character_splitter_respects_newlines():
    text = "Line one.\nLine two.\nLine three."
    splitter = CharacterTextSplitter(
        separators=["\n"],
        chunk_size=20,
        chunk_overlap=0,
    )
    chunks = splitter.split_text(text)
    assert len(chunks) >= 2
    assert chunks[0].startswith("Line")
