from typing import List
import re


def clean_text(text: str) -> str:
    """
    Clean extracted PDF text.
    Removes extra spaces, special characters and empty lines.
    """
    # Fix accented characters FIRST
    text = text.replace('´e', 'é')
    text = text.replace('´a', 'à')
    text = text.replace('´u', 'ù')
    text = text.replace('`e', 'è')

    # Then replace remaining special chars
    text = text.replace('´', "'")
    text = text.replace('`', "'")

    # Replace multiple spaces with single space
    text = re.sub(r' +', ' ', text)

    # Replace multiple newlines with single newline
    text = re.sub(r'\n+', '\n', text)

    # Remove leading/trailing whitespace per line
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(line for line in lines if line)

    return text


def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Split text into chunks with overlap.
    Tries to cut at sentence boundaries (. ! ?)
    Raises ValueError if chunk_size <= overlap.
    """
    if chunk_size <= overlap:
        raise ValueError(f"chunk_size ({chunk_size}) must be greater than overlap ({overlap})")

    if not text.strip():
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end < len(text):
            # Try to cut at sentence boundary
            cut = max(
                text.rfind('.', start, end),
                text.rfind('!', start, end),
                text.rfind('?', start, end),
                text.rfind('\n', start, end)
            )
            if cut > start:
                end = cut + 1

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start = end - overlap

    return chunks


def chunk_documents(documents: List[dict]) -> List[dict]:
    """
    Chunk all documents and return list of chunks with metadata.
    Includes text cleaning and statistics.
    """
    all_chunks = []

    for doc in documents:
        cleaned_text = clean_text(doc["text"])
        chunks = split_text(cleaned_text)

        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"{doc['filename']}_chunk_{i}",
                "filename": doc["filename"],
                "chunk_index": i,
                "text": chunk,
                "chunk_size": len(chunk)
            })

        sizes = [len(c) for c in chunks]
        print(f"Done: {doc['filename']} - {len(chunks)} chunks")
        print(f"  Min size : {min(sizes)} chars")
        print(f"  Max size : {max(sizes)} chars")
        print(f"  Avg size : {int(sum(sizes)/len(sizes))} chars")

    print(f"\nTotal chunks: {len(all_chunks)}")
    return all_chunks


if __name__ == "__main__":
    from ingestion import load_all_pdfs

    documents = load_all_pdfs("data")
    chunks = chunk_documents(documents)

    print(f"\nFirst chunk :\n{chunks[0]['text']}")
    print(f"\nSecond chunk:\n{chunks[1]['text']}")