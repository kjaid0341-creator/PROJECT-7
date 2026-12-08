from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from load import load_pdf
from split import split_text

load_dotenv()

DEFAULT_PERSIST_DIR = "chroma_db"


def get_embeddings():
    return GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")


def build_vector_store(chunks, persist_directory=DEFAULT_PERSIST_DIR):
    embeddings = get_embeddings()
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
    )
    return vector_store


def load_vector_store(persist_directory=DEFAULT_PERSIST_DIR):
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=get_embeddings(),
    )


if __name__ == "__main__":

    text = load_pdf(
        "sample.pdf/DSA_Midterm_Reexam_Cpp14_Code_Pack.pdf"
    )

    chunks = split_text(text)

    vector_store = build_vector_store(chunks)

    print("Vector store created successfully!")

    print("Total chunks:", len(chunks))