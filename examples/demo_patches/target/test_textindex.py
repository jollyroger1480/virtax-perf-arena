"""Correctness tests for textindex. Standard library only: `python3 -m unittest`."""
import math
import unittest

from textindex import TextIndex, tokenize

DOCS = {
    1: "The quick brown fox jumps over the lazy dog",
    2: "A quick brown dog outpaces a quick fox",
    3: "Lazy afternoons: the dog sleeps, the fox hunts",
    4: "Brown bears and brown foxes share the forest",
    5: "quick quick quick",
    6: "The fox, the dog and the bear -- quick, brown and lazy",
}


def build(docs=DOCS):
    index = TextIndex()
    for doc_id, text in docs.items():
        index.add(doc_id, text)
    return index


def reference_search(docs, query, limit=10):
    """Slow, obviously-correct oracle used to cross-check the index."""
    tokenised = {doc_id: tokenize(text) for doc_id, text in docs.items()}
    terms = list(dict.fromkeys(tokenize(query)))
    if not terms or limit <= 0:
        return []
    frequencies = {term: sum(1 for tokens in tokenised.values() if term in tokens) for term in terms}
    if any(count == 0 for count in frequencies.values()):
        return []
    scored = []
    for doc_id, tokens in tokenised.items():
        if not all(term in tokens for term in terms):
            continue
        score = 0.0
        for term in terms:
            idf = math.log(1.0 + len(docs) / frequencies[term])
            score += (tokens.count(term) / len(tokens)) * idf
        scored.append((doc_id, score))
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[:limit]


class TokenizeTests(unittest.TestCase):
    def test_lowercases_and_splits_on_punctuation(self):
        self.assertEqual(tokenize("Hello, World! It's 2024."), ["hello", "world", "it", "s", "2024"])

    def test_empty_and_separator_only_text(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize(" ,;-- \n\t"), [])

    def test_keeps_non_ascii_letters_and_digits(self):
        self.assertEqual(tokenize("Café déjà-vu x9"), ["café", "déjà", "vu", "x9"])

    def test_trailing_token_without_separator(self):
        self.assertEqual(tokenize("alpha beta"), ["alpha", "beta"])


class IndexStructureTests(unittest.TestCase):
    def test_len_counts_documents(self):
        self.assertEqual(len(TextIndex()), 0)
        self.assertEqual(len(build()), len(DOCS))

    def test_document_frequency(self):
        index = build()
        self.assertEqual(index.document_frequency("quick"), 4)
        self.assertEqual(index.document_frequency("QUICK"), 4)
        self.assertEqual(index.document_frequency("bear"), 1)
        self.assertEqual(index.document_frequency("unicorn"), 0)

    def test_term_frequency(self):
        index = build()
        self.assertEqual(index.term_frequency("quick", 5), 3)
        self.assertEqual(index.term_frequency("quick", 2), 2)
        self.assertEqual(index.term_frequency("the", 6), 3)
        self.assertEqual(index.term_frequency("quick", 3), 0)
        self.assertEqual(index.term_frequency("unicorn", 1), 0)

    def test_duplicate_document_id_is_rejected(self):
        index = build()
        with self.assertRaises(ValueError):
            index.add(1, "again")
        self.assertEqual(len(index), len(DOCS))


class SearchTests(unittest.TestCase):
    def assertSameResults(self, actual, expected):
        self.assertEqual([doc for doc, _ in actual], [doc for doc, _ in expected])
        for (_, got), (_, want) in zip(actual, expected):
            self.assertAlmostEqual(got, want, places=12)

    def test_single_term(self):
        index = build()
        results = index.search("quick")
        self.assertEqual([doc for doc, _ in results], [5, 2, 1, 6])
        self.assertSameResults(results, reference_search(DOCS, "quick"))

    def test_two_terms_require_both(self):
        index = build()
        self.assertEqual(sorted(doc for doc, _ in index.search("lazy dog")), [1, 3, 6])

    def test_three_terms_require_all(self):
        index = build()
        results = index.search("quick brown lazy")
        self.assertEqual(sorted(doc for doc, _ in results), [1, 6])
        self.assertSameResults(results, reference_search(DOCS, "quick brown lazy"))

    def test_four_terms_require_all(self):
        index = build()
        results = index.search("the fox dog bear")
        self.assertEqual([doc for doc, _ in results], [6])

    def test_unknown_term_matches_nothing(self):
        index = build()
        self.assertEqual(index.search("unicorn"), [])
        self.assertEqual(index.search("quick unicorn"), [])

    def test_empty_query_and_non_positive_limit(self):
        index = build()
        self.assertEqual(index.search(""), [])
        self.assertEqual(index.search("?!"), [])
        self.assertEqual(index.search("quick", limit=0), [])
        self.assertEqual(index.search("quick", limit=-3), [])

    def test_query_is_case_insensitive_and_deduplicated(self):
        index = build()
        self.assertSameResults(index.search("QUICK Fox"), index.search("quick fox"))
        self.assertSameResults(index.search("fox fox FOX"), index.search("fox"))

    def test_limit_truncates_after_ranking(self):
        index = build()
        full = index.search("the", limit=10)
        self.assertSameResults(index.search("the", limit=2), full[:2])

    def test_ties_break_by_document_id(self):
        index = TextIndex()
        for doc_id in (9, 3, 7, 1):
            index.add(doc_id, "same words here")
        self.assertEqual([doc for doc, _ in index.search("words")], [1, 3, 7, 9])

    def test_scores_follow_documents_added_after_a_search(self):
        docs = dict(DOCS)
        index = build(docs)
        before = index.search("bear")
        for doc_id in (20, 21, 22):
            docs[doc_id] = "bear country: a bear and another bear"
            index.add(doc_id, docs[doc_id])
        after = index.search("bear")
        self.assertNotEqual(before, after)
        self.assertSameResults(after, reference_search(docs, "bear"))

    def test_matches_reference_on_synthetic_corpus(self):
        words = ["amber", "birch", "cedar", "delta", "ember", "fjord", "grove", "heath", "inlet", "jetty"]
        docs = {}
        state = 12345
        for doc_id in range(120):
            picked = []
            for _ in range(4 + doc_id % 9):
                state = (state * 1103515245 + 12345) % 2147483648
                picked.append(words[(state >> 8) % len(words)])
            docs[doc_id] = " ".join(picked)
        index = build(docs)
        for first in words:
            for second in words[::3]:
                for third in words[1::4]:
                    query = "%s %s %s" % (first, second, third)
                    self.assertSameResults(index.search(query, limit=7), reference_search(docs, query, limit=7))


if __name__ == "__main__":
    unittest.main()
