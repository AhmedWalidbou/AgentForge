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


def get_adaptive_chunk_size(text: str) -> int:
    """
    Calculate adaptive chunk size based on document length.
    Short doc  < 5000 chars  → chunk_size 300
    Medium doc < 20000 chars → chunk_size 500
    Long doc   > 20000 chars → chunk_size 800
    """
    length = len(text)

    if length < 5000:
        return 300
    elif length < 20000:
        return 500
    else:
        return 800


def split_text(text: str, chunk_size: int = None, overlap: int = 50) -> List[str]:
    """
    Split text into chunks with overlap.
    Tries to cut at sentence boundaries (. ! ?)
    Uses adaptive chunk size if chunk_size is not provided.
    Raises ValueError if chunk_size <= overlap.
    """
    if chunk_size is None:
        chunk_size = get_adaptive_chunk_size(text)

    if chunk_size <= overlap:
        raise ValueError(f"chunk_size ({chunk_size}) must be greater than overlap ({overlap})")

    if not text.strip():
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end < len(text):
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
    Includes text cleaning, adaptive chunk size and statistics.
    """
    all_chunks = []

    for doc in documents:
        cleaned_text = clean_text(doc["text"])
        chunk_size = get_adaptive_chunk_size(cleaned_text)
        chunks = split_text(cleaned_text, chunk_size=chunk_size)

        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"{doc['filename']}_chunk_{i}",
                "filename": doc["filename"],
                "chunk_index": i,
                "text": chunk,
                "chunk_size": len(chunk)
            })

        sizes = [len(c) for c in chunks]
        print(f"Done: {doc['filename']} - {len(chunks)} chunks (chunk_size={chunk_size})")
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