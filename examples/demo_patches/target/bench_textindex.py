"""Benchmark harness for textindex.

Builds an index over a deterministic synthetic corpus and runs a fixed query
mix. Corpus generation is excluded from the timing. Prints a checksum of every
ranked result, so two implementations can be compared for identical output,
and the elapsed time as `BENCH_MS=<milliseconds>`.

Usage: python3 bench_textindex.py [documents] [queries]
"""
import sys
import time
import zlib

from textindex import TextIndex

VOCABULARY_SIZE = 1200
WORDS_PER_DOC = 64


class Lcg:
    """Tiny deterministic generator, identical on every Python version."""

    def __init__(self, seed):
        self.state = seed

    def below(self, bound):
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        return (self.state >> 33) % bound


def skewed_word(rng):
    # Taking the smaller of two draws favours low ranks, giving a few very
    # common terms and a long tail of rare ones, as natural text has.
    return "w%d" % min(rng.below(VOCABULARY_SIZE), rng.below(VOCABULARY_SIZE))


def make_corpus(documents, rng):
    separators = (" ", ", ", ". ", " - ")
    corpus = []
    for _ in range(documents):
        parts = []
        for _ in range(WORDS_PER_DOC):
            word = skewed_word(rng)
            if rng.below(8) == 0:
                word = word.upper()
            parts.append(word)
            parts.append(separators[rng.below(len(separators))])
        corpus.append("".join(parts))
    return corpus


def make_queries(count, rng):
    queries = []
    for _ in range(count):
        terms = 1 + rng.below(3)
        queries.append(" ".join("w%d" % rng.below(40) for _ in range(terms)))
    return queries


def run(corpus, queries):
    index = TextIndex()
    for doc_id, text in enumerate(corpus):
        index.add(doc_id, text)
    checksum = 0
    for query in queries:
        for doc_id, score in index.search(query, limit=10):
            checksum = zlib.crc32(("%d:%.9f;" % (doc_id, score)).encode("ascii"), checksum)
    return len(index), checksum


def main(argv):
    documents = int(argv[1]) if len(argv) > 1 else 1500
    query_count = int(argv[2]) if len(argv) > 2 else 400
    rng = Lcg(20240607)
    corpus = make_corpus(documents, rng)
    queries = make_queries(query_count, rng)

    started = time.perf_counter()
    indexed, checksum = run(corpus, queries)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    print("DOCS=%d QUERIES=%d" % (indexed, len(queries)))
    print("RESULT_CHECKSUM=%08x" % checksum)
    print("BENCH_MS=%.3f" % elapsed_ms)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
