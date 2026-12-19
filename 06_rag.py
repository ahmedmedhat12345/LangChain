# RAG: embeddings + vector store + retrieval, used as an agent tool.
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import MODEL

load_dotenv()
from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings


# Small wrapper so LangChain can use fastembed directly (runs locally, no API key)
class LocalEmbeddings(Embeddings):
    def __init__(self):
        self.model = TextEmbedding("BAAI/bge-small-en-v1.5")

    # Embed many texts (used when we add the chunks)
    def embed_documents(self, texts):
        return [v.tolist() for v in self.model.embed(texts)]

    # Embed one text (used when we search)
    def embed_query(self, text):
        return next(iter(self.model.embed([text]))).tolist()

# 1) Load our text file
with open("data/company.txt", encoding="utf-8") as f:
    text = f.read()

# 2) Split the text into small chunks (small chunks = better search)
splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=20)
chunks = splitter.split_text(text)

# 3) Create embeddings (text -> numbers) locally, then store them in a vector store
embeddings = LocalEmbeddings()
vector_store = InMemoryVectorStore(embeddings)
vector_store.add_texts(chunks)


# 4) A tool that searches the vector store for the most similar chunks
@tool
def search_company_docs(query: str) -> str:
    """Search the company documents for information."""
    docs = vector_store.similarity_search(query, k=2)  # top 2 matches
    return "\n\n".join(doc.page_content for doc in docs)


# 5) The agent decides when to call the search tool
agent = create_agent(
    model=MODEL,
    tools=[search_company_docs],
    system_prompt="Answer only using the company documents. Use the search tool first.",
)

for question in ["Who is the CEO?", "How much is the Acme Picker and what is the warranty?"]:
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    print(f"Q: {question}\nA: {result['messages'][-1].content}\n")
