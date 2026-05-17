# retrieval/retriever.py
# wraps the FAISS embedder with langchain's retriever interface
# and formats the prompt that goes to the LLM
# spent a lot of time tuning the prompt template - this version works best

import os
from typing import List, Dict, Any

from langchain.schema import BaseRetriever, Document
from langchain.callbacks.manager import CallbackManagerForRetrieverRun
from pydantic import Field

from src.embedding.embedder import FAISSEmbedder


class RAGRetriever(BaseRetriever):
    # langchain compatible retriever backed by our FAISS index

    embedder: FAISSEmbedder = Field(...)
    top_k: int = Field(default=3)

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        results = self.embedder.search(query, top_k=self.top_k)
        docs = []
        for r in results:
            docs.append(
                Document(
                    page_content=r["text"],
                    metadata={
                        "source": r.get("source", ""),
                        "page": r.get("page", 0),
                        "score": r.get("score", 0.0),
                    },
                )
            )
        return docs


def build_context(chunks: List[Dict[str, Any]], max_tokens: int = 1024) -> str:
    # concatenate retrieved chunks into a single context string
    # rough token estimate using word count - not perfect but good enough
    context_parts = []
    token_count = 0

    for i, chunk in enumerate(chunks):
        text = chunk["text"].strip()
        approx_tokens = len(text.split())
        if token_count + approx_tokens > max_tokens:
            break
        context_parts.append(f"[Source {i+1}: {chunk.get('source', 'unknown')}]\n{text}")
        token_count += approx_tokens

    return "\n\n".join(context_parts)


def format_rag_prompt(question: str, context: str) -> str:
    # instruction format that matches what we use during fine-tuning
    # important: keep this consistent with train data format or quality drops
    return f"""### Instruction:
Use the following context to answer the question accurately and concisely.
If the answer is not contained in the context, say "I don't have enough information."

### Context:
{context}

### Question:
{question}

### Answer:"""


if __name__ == "__main__":
    embedder = FAISSEmbedder()
    embedder.load()

    retriever = RAGRetriever(embedder=embedder, top_k=3)
    query = "What is retrieval-augmented generation?"

    docs = retriever.get_relevant_documents(query)
    chunks = [{"text": d.page_content, "source": d.metadata["source"]} for d in docs]

    context = build_context(chunks)
    prompt = format_rag_prompt(query, context)

    print("=== prompt ===")
    print(prompt)
