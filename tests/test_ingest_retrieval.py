from app.config import CORPUS_DIR, Settings
from app.ingest import load_corpus, pack, sentence_units
from app.retriever import TfidfIndex
from app.text import estimate_tokens

SETTINGS = Settings()
CHUNKS = load_corpus(CORPUS_DIR, SETTINGS.chunk_target_tokens, SETTINGS.chunk_overlap_sentences)
INDEX = TfidfIndex(CHUNKS)


def test_phi_is_redacted_before_indexing():
    text = "\n".join(c.render() for c in CHUNKS)
    for raw in ("555-0142", "03/14/1958", "00482913", "010-7788", "07/22/1951"):
        assert raw not in text
    assert "[REDACTED" in text


def test_sentence_units_keep_abbreviations_and_list_numbers():
    assert sentence_units("Provider: Dr. A. Rao, MD. Seen today.") == ["Provider: Dr. A. Rao, MD.", "Seen today."]
    assert sentence_units("1. Type 2 diabetes. Stable.") == ["1. Type 2 diabetes.", "Stable."]


def test_pack_respects_budget_and_overlaps_one_sentence():
    units = [f"Sentence {i} mentions a medication change and a lab value." for i in range(12)]
    groups = pack(units, target_tokens=40, overlap=1)
    assert len(groups) > 2
    assert all(estimate_tokens(" ".join(g)) <= 40 for g in groups)
    assert all(a[-1] == b[0] for a, b in zip(groups, groups[1:]))


def test_every_chunk_carries_its_document_context():
    note = INDEX.by_id["note_001-c4"]
    assert note.section == "Assessment" and note.patient_id == "MOCK-1001"
    assert note.render().startswith("Internal Medicine Progress Note | MOCK-1001 | Assessment")


def test_member_filter_blocks_other_patients():
    hits = INDEX.search("diabetes kidney disease", 5, {"MOCK-1002"})
    assert hits and all(h.chunk.patient_id in (None, "MOCK-1002") for h in hits)


def test_off_topic_query_retrieves_nothing():
    assert INDEX.search("What is the capital of France?", 5) == []


def test_policy_question_ranks_the_right_section_first():
    hits = INDEX.search("Are audio-only telephone visits acceptable for submission?", 3)
    assert hits[0].chunk.id == "policy_acme_payer-c2"


def test_without_member_id_only_one_patient_is_eligible():
    hits = INDEX.search("What is the maximum metformin dose for a patient with eGFR below 30?", 5)
    assert len({h.chunk.patient_id for h in hits if h.chunk.patient_id}) == 1
