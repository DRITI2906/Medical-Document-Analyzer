import argparse
import json
import os
from ingestion.pdf_parser import extract_text_from_pdf
from chunking.page_chunker import chunk_pages
from extraction.clause_extractor import ClauseExtractor
from risk.risk_analyzer import RiskAnalyzer
from rag.vector_store import VectorStore
from rag.grounded_qa import GroundedQA
from summarization.summarizer import Summarizer
from utils.llm_client import LLMClient
from utils.logger import setup_logger

def main():
    parser = argparse.ArgumentParser(description="Medical Document Analyzer MVP")
    parser.add_argument("--file", type=str, required=True, help="Path to the medical PDF document")
    parser.add_argument("--query", type=str, help="Specific question to ask the document")
    args = parser.parse_args()

    logger = setup_logger()
    logger.info("Starting Medical Document Analysis...")
    
    # 1. Ingestion
    logger.info(f"Ingesting: {args.file}")
    pages_content = extract_text_from_pdf(args.file)
    if not pages_content:
        logger.error("Failed to extract content from PDF.")
        return

    # 2. Chunking
    logger.info("Chunking content...")
    chunks = chunk_pages(pages_content)
    
    # Initialize Clients/Modules
    llm_client = LLMClient()
    extractor = ClauseExtractor(llm_client)
    risk_analyzer = RiskAnalyzer(llm_client)
    vector_store = VectorStore()
    summarizer = Summarizer(llm_client)

    # 3. Extraction
    logger.info("Extracting clinical clauses...")
    clauses = extractor.extract_clauses(chunks)
    
    # 4. Risk Flagging
    logger.info("Analyzing risks...")
    risks = risk_analyzer.analyze_risks(clauses)

    # 5. RAG Setup
    logger.info("Building vector index for RAG...")
    vector_store.add_chunks(chunks)
    qa_engine = GroundedQA(vector_store, llm_client)

    # 6. Summarization
    logger.info("Generating role-based summaries...")
    full_text = "\n".join([p["text"] for p in pages_content])
    summaries = summarizer.generate_summaries(clauses, full_text)

    # Output Results
    print("\n" + "="*50)
    print("MEDICAL DOCUMENT ANALYSIS REPORT")
    print("="*50)
    print("\nDISCLAIMER: This system performs document analysis only and does not provide medical advice.")
    
    print("\n--- EXTRACTED CLAUSES ---")
    for c in clauses:
        print(f"[{c.clause_type}] (Page {c.page}, Conf: {c.confidence:.2f}): {c.text}")

    print("\n--- RISK FLAGS ---")
    for r in risks:
        print(f"[{r.severity}] {r.risk}: {r.reason}")
        print(f"    Recommendation: {r.recommendation}")

    print("\n--- SUMMARIES ---")
    for role, summary in summaries.items():
        print(f"\n[{role} Summary]:\n{summary}")

    if args.query:
        print(f"\n--- Q&A: {args.query} ---")
        answer = qa_engine.answer_question(args.query)
        print(f"Answer: {answer}")

    print("\n" + "="*50)
    logger.info("Analysis complete.")

if __name__ == "__main__":
    main()
