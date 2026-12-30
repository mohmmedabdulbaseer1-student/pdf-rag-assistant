import os
import glob
import time
from rag_engine import PDFRagEngine

def main():
    print("=== PDF RAG Assistant (Gemini Embeddings + Cosine Search) ===")
    
    # Automatically find all PDFs in the current folder
    pdf_files = glob.glob("*.pdf")
    if not pdf_files:
        print("No PDF files found in this folder! Drop any PDF here and run again.")
        return

    # Let you pick if there are multiple PDFs, or auto-select if there is only one
    if len(pdf_files) == 1:
        selected_pdf = pdf_files[0]
    else:
        print("\nAvailable PDFs:")
        for idx, file in enumerate(pdf_files, start=1):
            print(f"  {idx}. {file}")
        choice = int(input("\nEnter the number of the PDF to chat with: ")) - 1
        selected_pdf = pdf_files[choice]

    # Create a dedicated vector store file for this specific PDF
    store_name = f"{os.path.splitext(selected_pdf)[0]}_vectors.json"
    rag = PDFRagEngine(store_path=store_name)

    if not rag.load_store():
        rag.ingest_pdf(selected_pdf)
    else:
        print(f"Loaded existing vector index from {store_name}!")

    print(f"\nReady! Ask any question about '{selected_pdf}' (type 'exit' to quit):\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in ["exit", "quit"]:
            break
        if not q:
            continue

        t0 = time.time()
        try:
            res = rag.ask(q)
            print(f"\nAI ({round(time.time() - t0, 2)}s) [Pages {res['pages']}]:\n{res['answer']}\n")
        except Exception as e:
            print(f"\nError: {e}\n")

if __name__ == "__main__":
    main()
