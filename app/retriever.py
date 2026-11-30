import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .ingest import Chunk
from .text import MEMBER_ID, terms


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def features(text: str) -> list[str]:
    unigrams = terms(text)
    return unigrams + [f"{a}_{b}" for a, b in zip(unigrams, unigrams[1:])]


class TfidfIndex:
    """In-memory TF-IDF vector store (unigrams + bigrams, clinical abbreviation expansion)."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        docs = [features(c.render()) for c in chunks]
        self.vocab = {t: i for i, t in enumerate(sorted({t for d in docs for t in d}))}
        df = np.zeros(len(self.vocab))
        for doc in docs:
            for term in set(doc):
                df[self.vocab[term]] += 1
        self.idf = np.log((1 + len(chunks)) / (1 + df)) + 1.0
        self.matrix = np.vstack([self._vector(d) for d in docs])
        self.by_id = {c.id: c for c in chunks}
        self.by_doc: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            self.by_doc.setdefault(chunk.doc_id, []).append(chunk)

    def _vector(self, feats: list[str]) -> np.ndarray:
        vec = np.zeros(len(self.vocab))
        for term, count in Counter(feats).items():
            idx = self.vocab.get(term)
            if idx is not None:
                vec[idx] = (1 + math.log(count)) * self.idf[idx]
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def search(self, query: str, k: int, member_ids: set[str] = frozenset()) -> list[Hit]:
        # Notes from two patients never share a context: an explicit member ID is a hard filter, and
        # without one only the best-matching patient's notes are eligible. Notes and policies get
        # separate top-k slots so the rules can't crowd out the patient's evidence, or the reverse.
        q = self._vector(features(MEMBER_ID.sub(" ", query) if member_ids else query))
        if not q.any():
            return []
        scores = self.matrix @ q
        if not member_ids:
            best = next((self.chunks[i] for i in np.argsort(-scores)
                         if scores[i] > 0 and self.chunks[i].patient_id), None)
            member_ids = {best.patient_id} if best else set()
        patient = self._top(scores, k, lambda c: c.patient_id in member_ids)
        general = self._top(scores, k, lambda c: c.patient_id is None)
        return sorted(patient + general, key=lambda h: -h.score)

    def _top(self, scores: np.ndarray, k: int, allowed) -> list[Hit]:
        hits = []
        for idx in np.argsort(-scores):
            if scores[idx] <= 0 or len(hits) == k:
                break
            if allowed(self.chunks[idx]):
                hits.append(Hit(self.chunks[idx], float(scores[idx])))
        return hits

    def neighbors(self, chunk: Chunk, window: int = 1) -> list[Chunk]:
        siblings = self.by_doc[chunk.doc_id]
        i = siblings.index(chunk)
        return siblings[max(0, i - window): i + window + 1]
