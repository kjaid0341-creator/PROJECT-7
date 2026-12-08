import os
from load import load_pdf
from split import split_text
from embed import build_vector_store, load_vector_store

PERSIST_DIR = "chroma_db"


def ask(store, question, k=3):
    results = store.similarity_search(question, k=k)
    return "\n\n".join(r.page_content for r in results)


if __name__ == "__main__":
    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        store = load_vector_store(PERSIST_DIR)
        print(f"Loaded existing Chroma vector store from '{PERSIST_DIR}'.")
    else:
        text = load_pdf("sample.pdf/DSA_Midterm_Reexam_Cpp14_Code_Pack.pdf")
        chunks = split_text(text)
        store = build_vector_store(chunks, persist_directory=PERSIST_DIR)
        print(f"Vector store created with {len(chunks)} chunks in '{PERSIST_DIR}'.")

    question = input("Ask a question: ")
    context = ask(store, question)
    print("\nRetrieved context:")
    print(context)