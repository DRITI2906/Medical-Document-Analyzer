from typing import List
from extraction.clause_extractor import MedicalClause
from utils.llm_client import LLMClient

class Summarizer:
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def generate_summaries(self, clauses: List[MedicalClause], full_text: str):
        summary_results = {}
        
        clauses_context = "\n".join([f"- {c.clause_type}: {c.text}" for c in clauses])
        
        roles = {
            "Doctor": "Focus on clinical highlights, diagnoses, medications, and test results using medical terminology.",
            "Patient": "Explain the findings in plain English, avoiding complex jargon. Focus on next steps and what it means for them.",
            "Executive": "Provide a high-level one-page overview, focusing on key risks, follow-ups, and major findings."
        }
        
        for role, instructions in roles.items():
            prompt = f"""
            Summarize the following medical document for a {role}.
            
            Instructions: {instructions}
            
            Rules:
            - No hallucinations.
            - No medical advice.
            - Use only the provided information.
            
            Key Extracted Info:
            {clauses_context}
            
            Full Document Content (Truncated if necessary):
            {full_text[:4000]}
            
            {role} Summary:
            """
            
            summary_results[role] = self.llm_client.generate_text(prompt)
            
        return summary_results
