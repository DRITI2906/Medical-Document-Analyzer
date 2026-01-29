import json
from pydantic import BaseModel, Field
from typing import List, Optional
from utils.llm_client import LLMClient

class MedicalClause(BaseModel):
    clause_type: str = Field(..., description="Diagnosis, Medication, Dosage, Duration, Allergies, Contraindications, Test Results, Follow-up Instructions, Warnings")
    text: str = Field(..., description="The explicit text from the document")
    page: int
    confidence: float = Field(..., ge=0, le=1)

class ClauseExtractor:
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client
        self.taxonomy = [
            "Diagnosis", "Medication", "Dosage", "Duration", 
            "Allergies", "Contraindications", "Test Results", 
            "Follow-up Instructions", "Warnings"
        ]

    def extract_clauses(self, chunks: List[dict], batch_size: int = 3) -> List[MedicalClause]:
        """
        Extracts medical clauses from chunks in batches to reduce LLM API calls.
        """
        all_clauses = []
        
        # Batching logic: iterate through chunks in steps of batch_size
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            
            # Format the batch for the prompt
            batch_text = ""
            for chunk in batch:
                batch_text += f"--- START CHUNK (Page {chunk['page']}) ---\n{chunk['text']}\n--- END CHUNK ---\n\n"

            prompt = f"""
            Extract medical information from the following BATCH of document chunks.
            Taxonomy: {', '.join(self.taxonomy)}
            
            Rules:
            - Extract ONLY explicit information from the text.
            - No inference or hallucinations.
            - Return a single JSON object with a 'clauses' list containing ALL extracted items from ALL chunks in this batch.
            - Each clause MUST have: clause_type, text, page (integer), and confidence (0-1).
            
            Chunks to process:
            {batch_text}
            
            Response format:
            {{ "clauses": [ {{ "clause_type": "...", "text": "...", "page": 1, "confidence": 0.9 }} ] }}
            """
            
            # Call LLM (Client handles caching and backoff)
            json_str = self.llm_client.generate_json(prompt)
            
            if json_str:
                try:
                    # Clean the JSON string if necessary
                    json_str = json_str.strip()
                    if json_str.startswith("```json"):
                        json_str = json_str.replace("```json", "").replace("```", "").strip()
                    
                    data = json.loads(json_str)
                    for item in data.get("clauses", []):
                        all_clauses.append(MedicalClause(**item))
                except Exception as e:
                    print(f"Error parsing Extraction Batch JSON: {e}")
                    
        return all_clauses
