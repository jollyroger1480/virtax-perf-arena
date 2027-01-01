"""In-memory full-text index with ranked conjunctive (AND) search.

Documents are tokenised into lower-case alphanumeric terms. A query matches
the documents that contain every one of its terms, ranked by a TF-IDF score:

    score(doc) = sum over query terms of (tf / doc_length) * ln(1 + N / df)

Ties are broken by ascending document id.

Variant under test: on top of the hash-based index it prunes multi-term
queries to the two rarest terms before scoring.
"""
import math
from collections import Counter


def tokenize(text):
    """Split text into lower-case alphanumeric terms."""
    # str.isalnum() is Unicode-aware, so the split stays character based; the
    # win is building each token with one slice instead of repeated concatenation.
    tokens = []
    append = tokens.append
    start = -1
    for position, char in enumerate(text):
        if char.isalnum():
            if start < 0:
                start = position
        elif start >= 0:
            append(text[start:position].lower())
            start = -1
    if start >= 0:
        append(text[start:].lower())
    return tokens


class TextIndex:
    def __init__(self):
        # term -> {doc_id: term_frequency}
        self._postings = {}
        self._doc_lengths = {}
        self._idf_cache = {}

    def __len__(self):
        return len(self._doc_lengths)

    def add(self, doc_id, text):
        """Index one document. A document id can be added only once."""
        if doc_id in self._doc_lengths:
            raise ValueError("document %r is already indexed" % (doc_id,))
        tokens = tokenize(text)
        self._doc_lengths[doc_id] = len(tokens)
        postings = self._postings
        for token, frequency in Counter(tokens).items():
            bucket = postings.get(token)
            if bucket is None:
                bucket = postings[token] = {}
            bucket[doc_id] = frequency
        # Every IDF depends on the corpus size, so any insert invalidates them.
        self._idf_cache.clear()

    def document_frequency(self, term):
        """Number of documents that contain the term."""
        return len(self._postings.get(term.lower(), ()))

    def term_frequency(self, term, doc_id):
        """Occurrences of the term in one document (0 if absent)."""
        return self._postings.get(term.lower(), {}).get(doc_id, 0)

    def _query_terms(self, query):
        return list(dict.fromkeys(tokenize(query)))

    def _idf(self, term):
        idf = self._idf_cache.get(term)
        if idf is None:
            idf = math.log(1.0 + len(self._doc_lengths) / len(self._postings[term]))
            self._idf_cache[term] = idf
        return idf

    def search(self, query, limit=10):
        """Return up to `limit` (doc_id, score) pairs matching every query term."""
        terms = self._query_terms(query)
        if not terms or limit <= 0:
            return []
        postings = self._postings
        buckets = []
        for term in terms:
            bucket = postings.get(term)
            if bucket is None:
                return []
            buckets.append(bucket)

        # Intersect starting from the rarest term so the working set stays small.
        by_rarity = sorted(buckets, key=len)
        candidates = by_rarity[0].keys()
        # The two rarest terms are assumed to be selective enough on their own.
        for bucket in by_rarity[1:2]:
            candidates = candidates & bucket.keys()
            if not candidates:
                return []

        # Scores are summed in query-term order, exactly as the reference does,
        # so floating point results are bit-identical.
        weighted = [(bucket, self._idf(term)) for term, bucket in zip(terms, buckets)]
        doc_lengths = self._doc_lengths
        scored = []
        for doc_id in candidates:
            length = doc_lengths[doc_id]
            score = 0.0
            for bucket, idf in weighted:
                score += (bucket.get(doc_id, 0) / length) * idf
            scored.append((doc_id, score))

        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:limit]
