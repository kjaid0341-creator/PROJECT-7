from nltk.data import retrieve
import os 
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from embed import build_vector_store
from retrieve import ask
from split import split_text
from load import load_pdf


load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash",verbose=True)
def ask(question,context):
    prompt = ("answer from the context.context: {context}. \n Question: {question}")
    answer  =llm.invoke(prompt)
    return answer.content



if __name__  == "__main__":
    text = load_pdf("/Users/abhijain/Desktop/PROJECT-5/sample.pdf")
    texts = split_text(text)
    store = build_vector_store(texts)
    print("chat with your pdf: type 'exit' to quit")
    while True:
        question = input ("questions")
        if question.lower() == "exit":
            break
        # response = ask(question,store)
        # print(response)
        print(ask(question, retrieve(store.question)))

