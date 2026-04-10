import argparse
import os

from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage


CHROMA_DIR = "./chroma_db"

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Use the following excerpts from course notes to answer the question. "
     "If the answer is not contained in the excerpts, say "
     "\"I don't have enough information to answer that.\"\n\n"
     "Context:\n{context}"),
    ("human", "{input}"),
])

CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Given the conversation history and a follow-up question, "
     "rephrase the follow-up as a self-contained standalone question. "
     "Return ONLY the rephrased question, nothing else."),
    ("placeholder", "{history}"),
    ("human", "{question}"),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Use the following excerpts from course notes to answer the question. "
     "If the answer is not in the excerpts, say "
     "\"I don't have enough information to answer that.\"\n\n"
     "Context:\n{context}"),
    ("placeholder", "{history}"),
    ("human", "{question}"),
])


def query(question: str, k: int = 4, embedding=None) -> dict:
    if embedding is None:
        embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding)
    docs = db.similarity_search(question, k=k)

    context = "\n\n".join(doc.page_content for doc in docs)
    messages = PROMPT.format_messages(context=context, input=question)

    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    answer = llm.invoke(messages).content

    return {"answer": answer, "source_documents": docs}


def query_with_history(
    question: str,
    history: list,
    k: int = 4,
    embedding=None,
) -> dict:
    """
    history: list of (human_str, ai_str) tuples from prior turns.
    Returns {"answer": str, "source_documents": list}.
    """
    if embedding is None:
        embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

    # Build LangChain message objects from raw history tuples
    def build_lc_history(history):
        msgs = []
        for human, ai in history:
            msgs.append(HumanMessage(content=human))
            msgs.append(AIMessage(content=ai))
        return msgs

    # Step 1: condense follow-up into standalone question (skip on first turn)
    if history:
        condense_messages = CONDENSE_PROMPT.format_messages(
            history=build_lc_history(history),
            question=question,
        )
        standalone = llm.invoke(condense_messages).content
    else:
        standalone = question

    # Step 2: retrieve relevant chunks using the standalone question
    db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding)
    docs = db.similarity_search(standalone, k=k)
    context = "\n\n".join(doc.page_content for doc in docs)

    # Step 3: generate answer with context + full history
    answer_messages = ANSWER_PROMPT.format_messages(
        context=context,
        history=build_lc_history(history),
        question=question,
    )
    answer = llm.invoke(answer_messages).content

    return {"answer": answer, "source_documents": docs}


def format_sources(source_docs: list) -> str:
    seen = []
    for doc in source_docs:
        meta = doc.metadata
        source = os.path.basename(meta.get("source", "unknown"))
        page = meta.get("page")
        entry = f"  - {source}" + (f", page {page + 1}" if page is not None else "")
        if entry not in seen:
            seen.append(entry)
    return "\n".join(seen)


def main():
    parser = argparse.ArgumentParser(description="Query your StudyRAG knowledge base")
    parser.add_argument("query", nargs="+", help="Your natural language question")
    parser.add_argument("--k", type=int, default=4, help="Number of chunks to retrieve (default: 4)")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY environment variable is not set.")

    if not os.path.isdir(CHROMA_DIR):
        raise SystemExit(f"ChromaDB not found at {CHROMA_DIR}. Run ingest.py first.")

    question = " ".join(args.query)
    print(f"\nQuestion: {question}\n")

    result = query(question, k=args.k)

    print(f"Answer:\n{result['answer']}\n")
    print(f"Sources:\n{format_sources(result['source_documents'])}")


if __name__ == "__main__":
    main()
