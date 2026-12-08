# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from load import load_pdf

# def split_text(text):
#     splitter=RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
#     chunks = splitter.create_document([text])
#     return chunks
    
# if __name__ == "__main__":
#     chunks = split_text(load_pdf())
#     print(len(chunks))
#     print(chunks[0].page_content)


from langchain_text_splitters import RecursiveCharacterTextSplitter
from load import load_pdf
def split_text(text, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.create_documents([text])
    return chunks
if __name__ == "__main__":
    text = load_pdf("sample.pdf/DSA_Midterm_Reexam_Cpp14_Code_Pack.pdf")
    chunks = split_text(text)
    print("Total chunks:", len(chunks))
    print("\nFirst chunk:")
    print(chunks[0].page_content)