from pypdf import PdfReader
import os


def load_pdf(file_path: str) -> str:
    """
    Load a PDF file and return all text content.
    """
    reader = PdfReader(file_path)
    text = ""

    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            text += f"\n--- Page {page_num + 1} ---\n"
            text += page_text

    return text


def load_all_pdfs(data_folder: str) -> list[dict]:
    """
    Load all PDF files from a folder.
    Returns a list of documents with metadata.
    """
    documents = []

    for filename in os.listdir(data_folder):
        if filename.endswith(".pdf"):
            file_path = os.path.join(data_folder, filename)
            print(f"Loading: {filename}")

            text = load_pdf(file_path)
            num_pages = len(PdfReader(file_path).pages)

            documents.append({
                "filename": filename,
                "text": text,
                "num_pages": num_pages
            })

            print(f"Done: {filename} - {num_pages} pages loaded")

    return documents


if __name__ == "__main__":
    documents = load_all_pdfs("data")

    for doc in documents:
        print(f"\nFile    : {doc['filename']}")
        print(f"Pages   : {doc['num_pages']}")
        print(f"Preview : {doc['text'][:200]}...")