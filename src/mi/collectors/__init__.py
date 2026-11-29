"""Collectors: fetch raw content from sources into the blob store and ``documents``.

Collection is uncapped and decoupled from processing: it stores bytes, parsed text and
coverage, and never calls an LLM or enqueues extraction work. Fetched content is untrusted
data; it is parsed to text and never executed or treated as instructions.
"""
