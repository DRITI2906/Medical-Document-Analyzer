from typing import List
from rag.vector_store import VectorStore
from utils.llm_client import LLMClient

class GroundedQA:
    def __init__(self, vector_store: VectorStore, llm_client: LLMClient):
        self.vector_store = vector_store
        self.llm_client = llm_client

    def answer_question(self, query: str) -> str:
        relevant_chunks = self.vector_store.search(query, k=4)
        
        if not relevant_chunks:
            return "Not specified in document."

        context_parts = []
        for chunk in relevant_chunks:
            context_parts.append(f"[Page {chunk['page']}]: {chunk['text']}")
        
        context = "\n\n".join(context_parts)
        
        prompt = f"""
        Answer the following question based ONLY on the provided context.
        If the information is missing, say "Not specified in document."
        Always cite the page numbers in your answer (e.g., [Page 1]).
        
        Context:
        {context}
        
        Question: {query}
        
        Answer:
        """
        
        return self.llm_client.generate_text(prompt)
