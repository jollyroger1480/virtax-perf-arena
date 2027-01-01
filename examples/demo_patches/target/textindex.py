"""In-memory full-text index with ranked conjunctive (AND) search.

Documents are tokenised into lower-case alphanumeric terms. A query matches
the documents that contain every one of its terms, ranked by a TF-IDF score:

    score(doc) = sum over query terms of (tf / doc_length) * ln(1 + N / df)

Ties are broken by ascending document id.
"""
import math


def tokenize(text):
    """Split text into lower-case alphanumeric terms."""
    tokens = []
    current = ""
    for char in text:
        if char.isalnum():
            current = current + char.lower()
        else:
            if current != "":
                tokens.append(current)
                current = ""
    if current != "":
        tokens.append(current)
    return tokens


class TextIndex:
    def __init__(self):
        # term -> list of (doc_id, term_frequency), in insertion order
        self._postings = {}
        self._doc_lengths = {}

    def __len__(self):
        return len(self._doc_lengths)

    def add(self, doc_id, text):
        """Index one document. A document id can be added only once."""
        if doc_id in self._doc_lengths:
            raise ValueError("document %r is already indexed" % (doc_id,))
        tokens = tokenize(text)
        self._doc_lengths[doc_id] = len(tokens)
        seen = []
        for token in tokens:
            if token in seen:
                continue
            seen.append(token)
            frequency = tokens.count(token)
            if token not in self._postings:
                self._postings[token] = []
            self._postings[token].append((doc_id, frequency))

    def document_frequency(self, term):
        """Number of documents that contain the term."""
        return len(self._postings.get(term.lower(), []))

    def term_frequency(self, term, doc_id):
        """Occurrences of the term in one document (0 if absent)."""
        for posting_doc, frequency in self._postings.get(term.lower(), []):
            if posting_doc == doc_id:
                return frequency
        return 0

    def _query_terms(self, query):
        terms = []
        for token in tokenize(query):
            if token not in terms:
                terms.append(token)
        return terms

    def search(self, query, limit=10):
        """Return up to `limit` (doc_id, score) pairs matching every query term."""
        terms = self._query_terms(query)
        if not terms or limit <= 0:
            return []
        for term in terms:
            if term not in self._postings:
                return []

        candidates = [doc_id for doc_id, _ in self._postings[terms[0]]]
        for term in terms[1:]:
            docs_with_term = [doc_id for doc_id, _ in self._postings[term]]
            candidates = [doc_id for doc_id in candidates if doc_id in docs_with_term]

        total_docs = len(self._doc_lengths)
        scored = []
        for doc_id in candidates:
            score = 0.0
            for term in terms:
                idf = math.log(1.0 + total_docs / len(self._postings[term]))
                score += (self.term_frequency(term, doc_id) / self._doc_lengths[doc_id]) * idf
            scored.append((doc_id, score))

        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:limit]
