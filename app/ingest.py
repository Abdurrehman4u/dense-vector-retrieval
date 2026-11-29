from app.config import settings
from app.rag import DenseIndex


if __name__ == "__main__":
    index = DenseIndex.load_or_build(
        settings.pdf_path, settings.index_path, settings.embedding_model
    )
    print(f"Indexed {len(index.chunks)} chunks with dense vectors from {settings.pdf_path.name}")
