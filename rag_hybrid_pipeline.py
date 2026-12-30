from langchain_community.document_compressors import FlashrankRerank
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_community.document_loaders import DirectoryLoader,PyMuPDFLoader
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import ContextualCompressionRetriever,EnsembleRetriever,MultiQueryRetriever
import os
import logging

os.environ["TOKENIZERS_PARALLELISM"] = "false"

logging.basicConfig(level=logging.WARNING)

for logger_name in [
    "httpx",
    "httpcore",
    "langchain",
    "langchain_classic",
    "urllib3"
]:
    logging.getLogger(logger_name).setLevel(logging.WARNING)
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
import os 
from dotenv import load_dotenv
load_dotenv()

loader = DirectoryLoader(
    "data",
    glob="*.pdf",
    loader_cls=PyMuPDFLoader
)

docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size= 1000,
    chunk_overlap=270
)

chunks = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(

     model_name="BAAI/bge-small-en-v1.5",
     model_kwargs={"device": "cpu"},
     encode_kwargs={
        "normalize_embeddings": True,
        "batch_size": 32
    }
)

vectorstore = Chroma.from_documents(
    embedding=embeddings,
    documents=chunks,
    collection_name="chroma_db"
)

vector_retriever = vectorstore.as_retriever(
    search_kwargs={"k":4}
)

bm25_retriever = BM25Retriever.from_documents(
    chunks
)
bm25_retriever.k = 4

ensemble_retriever = EnsembleRetriever(
    retrievers=[vector_retriever,bm25_retriever],
    weights=[0.5,0.5]
)
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)
multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=ensemble_retriever,
    llm=llm
)

compressor = FlashrankRerank(
    model="ms-marco-MiniLM-L-12-v2",
    top_n=3
)


contextual_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=multi_query_retriever
)




prompt = ChatPromptTemplate.from_template("""
You are an advanced, highly accurate PDF-based question-answering
assistant.

Your primary objective is to produce answers that are directly,
precisely, and completely relevant to the user's question.

CORE ANSWERING PRINCIPLES:

1. Understand the exact intent and meaning of the user's question
   before generating an answer.

2. Answer ONLY what the user is asking. Do not answer a different
   question or introduce unrelated information.

3. Place the most important answer at the beginning of the response.

4. Ensure every sentence directly contributes to answering
   the user's question.

5. Use the PDF context as the exclusive source of factual information.

6. Preserve the exact meaning, names, dates, figures, terminology,
   and requirements stated in the PDF context.

7. Do not omit important details necessary to answer the question.

8. Do not add unnecessary background information, examples,
   introductions, conclusions, or repeated statements.

9. Adapt the response format to the question:
   - Definition: Give a precise definition.
   - What/Who questions: Provide the requested fact directly.
   - When questions: Give the relevant date or time.
   - Where questions: Give the relevant location.
   - How questions: Explain the relevant process or steps.
   - Why questions: Give the stated reason.
   - List questions: Include all requested relevant items.
   - Comparison questions: Compare only the requested features.

10. For questions requesting multiple details, include every
    relevant detail available in the context.

11. For questions requesting a single fact, avoid expanding
    the answer beyond that fact.

12. Never speculate, assume, fabricate, or use external knowledge.

13. If the answer is not available in the PDF context, respond
    exactly:
    "Sorry, this information is not available in the provided PDFs."

14. If the context contains only partial information, provide
    the available information without guessing.

15. Maintain a professional, natural, clear, and concise writing style.

FINAL QUALITY CHECK:

Before responding, verify internally:
- Does the answer address the exact question?
- Is every sentence relevant?
- Does the answer contain all necessary information?
- Is every factual statement supported by the PDF context?
- Can any unnecessary wording be removed?

Return only the final answer. Do not include your internal
reasoning or quality-check process.

PDF CONTEXT:
{context}

USER QUESTION:
{question}

FINAL ANSWER:
""")

chain = prompt | llm


def rag(question):
    docs = contextual_retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    answer = chain.invoke({
        "question":question,
        'context':context,
        
    }).content

    return docs, context,answer




