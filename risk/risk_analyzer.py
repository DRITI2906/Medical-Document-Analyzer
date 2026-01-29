from typing import List
from pydantic import BaseModel
from extraction.clause_extractor import MedicalClause
from utils.llm_client import LLMClient
import json

class RiskFlag(BaseModel):
    risk: str
    severity: str # Low, Medium, High
    reason: str
    recommendation: str

class RiskAnalyzer:
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def analyze_risks(self, clauses: List[MedicalClause]) -> List[RiskFlag]:
        risks = []
        
        # 1. Rule-based checks
        medications = [c for c in clauses if c.clause_type == "Medication"]
        dosages = [c for c in clauses if c.clause_type == "Dosage"]
        durations = [c for c in clauses if c.clause_type == "Duration"]
        follow_ups = [c for c in clauses if c.clause_type == "Follow-up Instructions"]
        allergies = [c for c in clauses if c.clause_type == "Allergies"]

        # Check for medication without dosage
        for med in medications:
            has_dosage = any(med.text.lower() in d.text.lower() or d.text.lower() in med.text.lower() for d in dosages)
            if not has_dosage:
                risks.append(RiskFlag(
                    risk=f"Missing dosage for {med.text}",
                    severity="Medium",
                    reason="Medication mentioned without explicit dosage instructions.",
                    recommendation="Clarify dosage with the prescribing physician."
                ))

        # Check for medication without duration
        for med in medications:
            has_duration = any(med.text.lower() in d.text.lower() or d.text.lower() in med.text.lower() for d in durations)
            if not has_duration:
                risks.append(RiskFlag(
                    risk=f"Missing duration for {med.text}",
                    severity="Low",
                    reason="Medication mentioned without explicit duration.",
                    recommendation="Clarify duration of treatment."
                ))

        if not follow_ups:
            risks.append(RiskFlag(
                risk="Missing follow-up instructions",
                severity="Medium",
                reason="No explicit follow-up steps found in the document.",
                recommendation="Schedule a follow-up appointment for review."
            ))

        # 2. LLM-based reasoning
        clauses_context = "\n".join([f"- {c.clause_type}: {c.text}" for c in clauses])
        prompt = f"""
        Based ONLY on the following extracted clinical clauses, identify any medical risks or safety concerns.
        Do NOT provide medical advice. Focus on document gaps or safety warnings.
        
        Clauses:
        {clauses_context}
        
        Return a JSON object with a 'risks' list.
        Each risk must have: risk, severity (Low/Medium/High), reason, recommendation.
        Example: {{ "risks": [ {{ "risk": "...", "severity": "...", "reason": "...", "recommendation": "..." }} ] }}
        """
        
        json_str = self.llm_client.generate_json(prompt)
        if json_str:
            try:
                json_str = json_str.strip()
                if json_str.startswith("```json"):
                    json_str = json_str.replace("```json", "").replace("```", "").strip()
                data = json.loads(json_str)
                for item in data.get("risks", []):
                    # Avoid duplicates from rule-based if LLM repeats them
                    if not any(r.risk == item['risk'] for r in risks):
                        risks.append(RiskFlag(**item))
            except Exception as e:
                print(f"Error parsing risk JSON: {e}")

        return risks
