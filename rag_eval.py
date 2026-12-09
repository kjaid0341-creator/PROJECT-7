import os
import time
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from load import load_pdf
from split import split_text
from embed import DEFAULT_PERSIST_DIR, build_vector_store, load_vector_store
import retrieve as retriever

load_dotenv()

pdf_path = "sample.pdf/DSA_Midterm_Reexam_Cpp14_Code_Pack.pdf"

GOLDEN_SET = [
    (
        "How does Contains Duplicate detect duplicates in C++14?",
        "It uses an unordered_set to track seen elements; if an element is already in the set it returns true, otherwise it inserts it and returns false at the end.",
        "Return true if any number appears at least twice.",
    ),
    (
        "How does Binary Search handle a missing target in a sorted array?",
        "It searches with low, high, and mid pointers, and returns -1 if the target is absent.",
        "Return the index of target in a sorted array, or -1 if absent.",
    ),
    (
        "How is Diameter of Binary Tree measured in the code pack?",
        "It returns the longest path between any two nodes, measured in edges, by computing left and right subtree heights.",
        "Return the longest path between any two nodes, measured in edges.",
    ),
    (
        "How does Iterative Postorder Traversal work without recursion?",
        "It uses two stacks (s1 and s2) to process nodes iteratively and build the postorder traversal.",
        "Return postorder traversal without recursion, using two stacks.",
    ),
]

# Select retrieval function returning Document chunks (retrieve.py only defines ask() returning str)
if hasattr(retriever, "retrieve"):
    retrieve_fn = retriever.retrieve
elif hasattr(retriever, "retrieve_chunks"):
    retrieve_fn = retriever.retrieve_chunks
elif hasattr(retriever, "search"):
    retrieve_fn = retriever.search
else:
    retrieve_fn = lambda s, q: s.similarity_search(q, k=3)

# Load or build vector store
if os.path.exists(DEFAULT_PERSIST_DIR) and os.listdir(DEFAULT_PERSIST_DIR):
    store = load_vector_store(DEFAULT_PERSIST_DIR)
else:
    store = build_vector_store(split_text(load_pdf(pdf_path)), persist_directory=DEFAULT_PERSIST_DIR)

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


def _extract_text(response):
    content = response.content
    if isinstance(content, list):
        parts = [p["text"] if isinstance(p, dict) and "text" in p else str(p) for p in content]
        return "\n".join(parts).strip()
    return str(content).strip()


def ask(question, context):
    prompt = f"Answer using only the context.\nContext:\n{context}\n\nQuestion: {question}"
    return _extract_text(llm.invoke(prompt))


def judge_binary(prompt):
    reply = _extract_text(llm.invoke(prompt))
    return 1 if reply.startswith("1") else 0


# Evaluation lists
hits = []
rrs = []
grounded = []
correctness = []
times = []

# Evaluate questions
for question, ref_answer, ref_chunk in GOLDEN_SET:
    start = time.time()

    chunks = retrieve_fn(store, question)
    context = "\n".join(c.page_content for c in chunks)
    answer = ask(question, context)

    times.append(time.time() - start)

    rank = next(
        (
            i
            for i, c in enumerate(chunks, 1)
            if ref_chunk.lower() in c.page_content.lower()
        ),
        None,
    )

    hits.append(1 if rank else 0)
    rrs.append(1 / rank if rank else 0)
    grounded.append(
        judge_binary(
            f"Reply with ONLY 1 (grounded in context) or 0 (not grounded).\nContext:\n{context}\nAnswer:\n{answer}"
        )
    )
    correctness.append(
        judge_binary(
            f"Reply with ONLY 1 (factually matches reference) or 0 (does not match).\nReference:\n{ref_answer}\nAnswer:\n{answer}"
        )
    )

    print("\n================================")
    print(f"Question: {question}")
    print(f"Answer: {answer}")
    print(f"Context: {context[:300]}...")
    print(f"Rank: {rank}")
    print(f"Hit: {hits[-1]}")
    print(f"RR: {rrs[-1]}")
    print(f"Grounded: {grounded[-1]}")
    print(f"Correctness: {correctness[-1]}")

# Final results
print("\n========== FINAL RESULTS ==========")
print(f"Hit Rate: {sum(hits)}/{len(hits)}")
print(f"MRR: {sum(rrs)/len(rrs):.2f}")
print(f"Avg Groundedness: {sum(grounded)/len(grounded):.2f}")
print(f"Avg Correctness: {sum(correctness)/len(correctness):.2f}")
print(f"Avg Time: {sum(times)/len(times):.2f}s")
print("===================================")
