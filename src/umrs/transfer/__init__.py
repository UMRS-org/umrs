"""The transfer worker: fetches from external data sources (ADR-131 D-3, D-5).

A process of its own (``python -m umrs.transfer``), the only holder of the
key that opens a stored source credential and the only one that contacts a
source. The server hands it job attempts and listing requests by identifier
(``umrs.sources.worker_client``).
"""
