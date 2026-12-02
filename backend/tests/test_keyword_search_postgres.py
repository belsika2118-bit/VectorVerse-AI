import os

import pytest

URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not URL, reason="set TEST_DATABASE_URL to a migrated PostgreSQL database to run this test"
)


def test_postgres_full_text_search_stems_and_scopes():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from app.models.document import Chunk, ChunkEmbedding, Document
    from app.services.advanced_search import keyword_search

    engine = create_engine(URL)
    with engine.connect() as connection:
        transaction = connection.begin()
        session = Session(bind=connection)
        try:
            doc = Document(
                title="t", filename="t.txt", content_type="text/plain", size_bytes=1,
                sha256="f" * 64, text_chars=50, chunk_strategy="fixed", chunk_size=100,
                chunk_overlap=0,
                chunks=[
                    Chunk(chunk_index=0, text="The kitten sleeps on the sofa", char_start=0,
                          char_end=29, word_count=6),
                    Chunk(chunk_index=1, text="Interest rates rose sharply", char_start=30,
                          char_end=57, word_count=4),
                ],
            )
            session.add(doc)
            session.flush()
            for chunk in doc.chunks:
                session.add(ChunkEmbedding(chunk_id=chunk.id, provider="faiss", index_name="pgtest",
                                           record_id=f"r{chunk.id}", model_id="m"))
            session.flush()

            found, engine_name = keyword_search(
                session, provider="faiss", index_name="pgtest", query="kittens sleeping",
                limit=5, doc_ids=[], language="english")
            assert engine_name == "postgresql-fts"
            assert [cid for cid, _ in found] == [doc.chunks[0].id]  # stemming: kittens -> kitten

            none_simple, _ = keyword_search(
                session, provider="faiss", index_name="pgtest", query="kittens sleeping",
                limit=5, doc_ids=[], language="simple")
            assert none_simple == []  # no stemming with the 'simple' configuration

            other_doc, _ = keyword_search(
                session, provider="faiss", index_name="pgtest", query="kitten",
                limit=5, doc_ids=[doc.id + 1000], language="english")
            assert other_doc == []
        finally:
            session.close()
            transaction.rollback()