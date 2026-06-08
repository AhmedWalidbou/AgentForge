from typing import List


def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Split text into chunks with overlap.
    chunk_size : number of characters per chunk
    overlap    : number of characters shared between chunks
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
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start = end - overlap

    return chunks


def chunk_documents(documents: List[dict]) -> List[dict]:
    """
    Chunk all documents and return list of chunks with metadata.
    Includes statistics: min, max and average chunk size.
    """
    all_chunks = []

    for doc in documents:
        chunks = split_text(doc["text"])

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