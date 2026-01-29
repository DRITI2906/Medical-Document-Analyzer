# Medical Document Analyzer MVP

## Overview
An interview-ready MVP for automated medical document analysis using GenAI (Groq) and RAG. This system focuses on accuracy, grounding, and explainability.

**DISCLAIMER: This system performs document analysis only and does not provide medical advice.**

## Key Features
- **PDF Ingestion & Page-level Tracking**: Preserves page numbers for traceability.
- **Structured Clause Extraction**: Extracts specific medical entities (Diagnosis, Medication, etc.) with confidence scores.
- **Hybrid Risk Flagging**: Combines deterministic rules (e.g., missing dosage) with LLM-based safety reasoning.
- **Grounded RAG**: Q&A system that strictly answers from the document with page citations.
- **Role-Based Summarization**: Tailored summaries for Doctors, Patients, and Executives.

## Architecture
- `ingestion/`: Text extraction from PDFs.
- `chunking/`: Splitting text while maintaining metadata.
- `extraction/`: LLM-based structured data extraction.
- `risk/`: Safety and gap analysis.
- `rag/`: Vector search and grounded generation.
- `summarization/`: Audience-tailored reporting.

## Interview Q&A

### 1. How are hallucinations prevented?
- **Strict Grounding**: The RAG prompt explicitly forbids the model from using external knowledge. If the info isn't in the provided context, it returns "Not specified".
- **Structured Extraction**: Prompts for extraction use "explicit extraction only" rules and are constrained by Pydantic schemas.
- **Confidence Scores**: Each extraction includes a confidence score, allowing humans to review low-confidence items.

### 2. How are the outputs explainable?
- **Page-level Traceability**: Every extracted clause and RAG answer includes the source page number.
- **Reasoning Fields**: Risk flags include a `reason` field explaining why the system identified it as a concern.
- **Citations**: The system uses bracketed citations (e.g., [Page 3]) in all summaries and Q&A.

### 3. How can this extend to other domains (e.g., Legal)?
- **Taxonomy Swapping**: The `ClauseExtractor` can be reconfigured with a legal taxonomy (e.g., Parties, Effective Date, Liability Clauses).
- **Rule Adaptation**: The `RiskAnalyzer` can swap medical rules for legal compliance rules (e.g., missing signatures, conflicting dates).
- **Domain-Specific Summaries**: Summaries can be tailored for Lawyers, Clients, or Judges.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set your Google API Key in a `.env` file:
   ```
   GOOGLE_API_KEY=your_api_key_here
   ```
3. Run the analyzer:
   ```bash
   python main.py --file your_document.pdf --query "What is the prescribed medication?"
   ```

## Future Improvements
- **OCR Integration**: Handle scanned image PDFs using Tesseract or DocAI.
- **Multi-modal Support**: Analyze medical images (X-rays, MRIs) alongside text.
- **Evaluation Framework**: Implement RAGAS or similar for automated quality scoring.
