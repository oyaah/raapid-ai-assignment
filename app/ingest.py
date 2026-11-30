import re
from dataclasses import dataclass
from pathlib import Path

from .text import estimate_tokens

PHI_PATTERNS = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED-SSN]"),
    (re.compile(r"\bDOB:\s*\d{1,2}/\d{1,2}/\d{2,4}"), "DOB: [REDACTED]"),
    (re.compile(r"\bMRN:\s*\S+"), "MRN: [REDACTED]"),
    (re.compile(r"(?:\(\d{3}\)\s*|\b\d{3}[-.])?\b\d{3}-\d{4}\b"), "[REDACTED-PHONE]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[REDACTED-EMAIL]"),
]

_PATIENT_ID = re.compile(r"Patient ID:\s*(MOCK-\d{4})")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"])")
_NO_BREAK_AFTER = re.compile(r"(?:\b[A-Z][a-z]?\.|^\d+\.)$")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    doc_type: str
    title: str
    section: str
    patient_id: str | None
    text: str

    @property
    def header(self) -> str:
        return f"{self.title} | {self.patient_id or 'no patient'} | {self.section}"

    def render(self) -> str:
        return f"{self.header}\n{self.text}"

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.render())


def redact(text: str) -> str:
    for pattern, replacement in PHI_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def split_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    title, sections, name, lines = "", [], "Document header", []
    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            if any(l.strip() for l in lines):
                sections.append((name, "\n".join(lines)))
            name, lines = line[3:].strip(), []
        else:
            lines.append(line)
    if any(l.strip() for l in lines):
        sections.append((name, "\n".join(lines)))
    return title, sections


def sentence_units(body: str) -> list[str]:
    units = []
    for line in body.splitlines():
        merged: list[str] = []
        for piece in _SENTENCE_BREAK.split(line.strip()):
            if merged and _NO_BREAK_AFTER.search(merged[-1]):
                merged[-1] += " " + piece
            elif piece:
                merged.append(piece)
        units.extend(merged)
    return units


def pack(units: list[str], target_tokens: int, overlap: int) -> list[list[str]]:
    groups, current = [], []
    for unit in units:
        if current and estimate_tokens(" ".join(current + [unit])) > target_tokens:
            groups.append(current)
            current = current[-overlap:] if overlap else []
        current = current + [unit]
    if current:
        groups.append(current)
    return groups


def chunk_document(doc_id: str, text: str, target_tokens: int, overlap: int) -> list[Chunk]:
    title, sections = split_sections(text)
    match = _PATIENT_ID.search(text)
    patient_id = match.group(1) if match else None
    doc_type = "note" if doc_id.startswith("note") else "policy"
    chunks = []
    for section, body in sections:
        for group in pack(sentence_units(body), target_tokens, overlap):
            chunk_id = f"{doc_id}-c{len(chunks) + 1}"
            chunks.append(Chunk(chunk_id, doc_id, doc_type, title, section, patient_id, "\n".join(group)))
    return chunks


def load_corpus(corpus_dir: Path, target_tokens: int, overlap: int) -> list[Chunk]:
    chunks = []
    for path in sorted(corpus_dir.glob("*.md")):
        chunks.extend(chunk_document(path.stem, redact(path.read_text()), target_tokens, overlap))
    return chunks
