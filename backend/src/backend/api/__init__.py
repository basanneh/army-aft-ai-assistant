"""The HTTP API over the grounded RAG pipeline (AFT-024).

Transport only: validation, dependency lifetime, error mapping and the public
JSON contract. Retrieval, prompting, generation and citation logic stay in
their own packages. Start from :func:`backend.api.app.create_app`.
"""
