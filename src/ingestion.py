from pypdf import PdfReader
import os


def load_pdf(file_path: str) -> str:
    """
    Load a PDF file and return all text content.
    Raises FileNotFoundError if the file does not exist.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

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
    Raises ValueError if folder is empty or has no PDFs.
    Returns a list of documents with metadata and statistics.
    """
    if not os.path.exists(data_folder):
        raise ValueError(f"Folder not found: {data_folder}")

    pdf_files = [f for f in os.listdir(data_folder) if f.endswith(".pdf")]

    if not pdf_files:
        raise ValueError(f"No PDF files found in: {data_folder}")

    documents = []

    for filename in pdf_files:
        file_path = os.path.join(data_folder, filename)
        print(f"Loading: {filename}")

        text = load_pdf(file_path)
        num_pages = len(PdfReader(file_path).pages)
        num_chars = len(text)

        documents.append({
            "filename": filename,
            "text": text,
            "num_pages": num_pages,
            "num_chars": num_chars
        })

        print(f"Done: {filename} - {num_pages} pages - {num_chars} characters")

    print(f"\nTotal documents loaded: {len(documents)}")
    return documents


if __name__ == "__main__":
    documents = load_all_pdfs("data")

    for doc in documents:
        print(f"\nFile     : {doc['filename']}")
        print(f"Pages    : {doc['num_pages']}")
        print(f"Chars    : {doc['num_chars']}")
        print(f"Preview  : {doc['text'][:200]}...")