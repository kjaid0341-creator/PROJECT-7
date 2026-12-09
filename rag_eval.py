from load import load_pdf
from split import split_text
from embed import build_vector_store
from retrieve import retrieve
from ask import ask
import time
pdf_path = "sample.pdf/DSA_Midterm_Reexam_Cpp14_Code_Pack.pdf"
GOLDEN_SET = [

    (
        "How does Contains Duplicate detect duplicates in C++14?",
        "It uses an unordered_set to track seen elements; if an element is already in the set it returns true, otherwise it inserts it and returns false at the end.",
        "Return true if any number appears at least twice."
    ),

    (
        "How does Binary Search handle a missing target in a sorted array?",
        "It searches with low, high, and mid pointers, and returns -1 if the target is absent.",
        "Return the index of target in a sorted array, or -1 if absent."
    ),

    (
        "How is Diameter of Binary Tree measured in the code pack?",
        "It returns the longest path between any two nodes, measured in edges, by computing left and right subtree heights.",
        "Return the longest path between any two nodes, measured in edges."
    ),

    (
        "How does Iterative Postorder Traversal work without recursion?",
        "It uses two stacks (s1 and s2) to process nodes iteratively and build the postorder traversal.",
        "Return postorder traversal without recursion, using two stacks."
    )

]

store = build_vector_store(split_text(load_pdf(pdf_path)))


hits = []
rrs = []
grounded = []
correctness = []
times = []

for question, ref_answer, ref_chunk in GOLDEN_SET:

    start = time.time()
    chunks = retrieve(store, question)
    context = "\n".join(
        [c.page_content for c in chunks]
    )
    answer, chunks = ask(question, chunks)
    times.append(time.time() - start)
    rank = next(
        (
            i for i, c in enumerate(chunks, 1)
            if ref_chunk.lower() in c.page_content.lower()
        ),
        None
    )
    hits.append(1 if rank else 0)
    rrs.append(1 / rank if rank else 0)
    grounded.append(
        1 if ref_chunk.lower() in context.lower() else 0
    )
    correctness.append(
        1 if ref_answer.lower() in answer.lower() else 0
    )
    print("\n================================")
    print(f"Question: {question}")
    print(f"Answer: {answer}")
    print(f"Context: {context}")
    print(f"Rank: {rank}")
    print(f"Hit: {hits[-1]}")
    print(f"RR: {rrs[-1]}")
    print(f"Grounded: {grounded[-1]}")
    print(f"Correctness: {correctness[-1]}")

print("\n========== FINAL RESULTS ==========")

print("Hit Rate:", sum(hits) / len(hits))
print("MRR:", sum(rrs) / len(rrs))
print("Groundedness:", sum(grounded) / len(grounded))
print("Correctness:", sum(correctness) / len(correctness))
print("Average Response Time:", sum(times) / len(times))

print("===================================")
