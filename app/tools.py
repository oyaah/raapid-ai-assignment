import json
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from datetime import date

from .text import terms

# Illustrative subset of ICD-10-CM with CMS-HCC V28 categories, for the demo only.
# Verify against the official CMS mapping before any real use.
ICD10_TABLE: dict[str, tuple[str, int | None]] = {
    "E11.22": ("Type 2 diabetes mellitus with diabetic chronic kidney disease", 37),
    "E11.65": ("Type 2 diabetes mellitus with hyperglycemia", 38),
    "E11.9": ("Type 2 diabetes mellitus without complications", 38),
    "N18.31": ("Chronic kidney disease, stage 3a", 329),
    "N18.32": ("Chronic kidney disease, stage 3b", 328),
    "N18.4": ("Chronic kidney disease, stage 4 (severe)", 327),
    "N18.5": ("Chronic kidney disease, stage 5", 326),
    "I10": ("Essential (primary) hypertension", None),
    "I12.9": (
        "Hypertensive chronic kidney disease with stage 1 through stage 4 chronic kidney disease, "
        "or unspecified chronic kidney disease",
        None,
    ),
    "I50.22": ("Chronic systolic (congestive) heart failure", 226),
    "I50.9": ("Heart failure, unspecified", 226),
    "I21.9": ("Acute myocardial infarction, unspecified", 228),
    "I25.2": ("Old myocardial infarction", None),
    "J44.1": ("Chronic obstructive pulmonary disease with (acute) exacerbation", 280),
    "J44.9": ("Chronic obstructive pulmonary disease, unspecified", 280),
    "F17.210": ("Nicotine dependence, cigarettes, uncomplicated", None),
    "F33.0": ("Major depressive disorder, recurrent, mild", None),
    "F33.1": ("Major depressive disorder, recurrent, moderate", 155),
    "M06.9": ("Rheumatoid arthritis, unspecified", 93),
    "E78.5": ("Hyperlipidemia, unspecified", None),
    "J30.2": ("Other seasonal allergic rhinitis", None),
}

HCC_V28_LABELS = {
    37: "Diabetes with Chronic Complications",
    38: "Diabetes with Glycemic, Unspecified, or No Complications",
    93: "Rheumatoid Arthritis and Other Specified Inflammatory Rheumatic Disorders",
    155: "Major Depression, Moderate or Severe, without Psychosis",
    226: "Heart Failure, Except End-Stage and Acute",
    228: "Acute Myocardial Infarction",
    280: "Chronic Obstructive Pulmonary Disease, Interstitial Lung Disorders, and Other Chronic Lung Disorders",
    326: "Chronic Kidney Disease, Stage 5",
    327: "Chronic Kidney Disease, Severe (Stage 4)",
    328: "Chronic Kidney Disease, Moderate (Stage 3B)",
    329: "Chronic Kidney Disease, Moderate (Stage 3, Except 3B)",
}

MEMBERS = {
    "MOCK-1001": ("2025-01-01", "2027-12-31"),
    "MOCK-1002": ("2024-01-01", "2027-12-31"),
    "MOCK-1003": ("2026-01-01", "2027-12-31"),
    "MOCK-1004": ("2025-07-01", "2027-12-31"),
    "MOCK-1005": ("2023-01-01", "2025-12-31"),
}
CONFLICTING_CODES = {
    frozenset({"I10", "I12.9"}): "I12.9 already covers hypertension with CKD",
    frozenset({"I21.9", "I25.2"}): "acute and old myocardial infarction for the same event",
    frozenset({"E11.9", "E11.22"}): "'without complications' conflicts with a complication code",
    frozenset({"E11.9", "E11.65"}): "'without complications' conflicts with a complication code",
    frozenset({"J44.9", "J44.1"}): "unspecified COPD alongside COPD with exacerbation",
}

SLOW_MEMBERS = {"MOCK-9999"}
SLOW_SECONDS = 3.0


def normalize_code(raw: str) -> str:
    code = raw.strip().upper().replace(" ", "")
    if "." not in code and len(code) > 3:
        code = f"{code[:3]}.{code[3:]}"
    return code


def _entry(code: str) -> dict:
    description, hcc = ICD10_TABLE.get(code, (None, None))
    return {
        "code": code,
        "valid": description is not None,
        "description": description,
        "hcc_v28": hcc,
        "hcc_v28_label": HCC_V28_LABELS.get(hcc),
    }


def icd10_lookup(codes: list[str] | None = None, search: str | None = None) -> dict:
    if not codes and not search:
        raise ValueError("provide 'codes' and/or 'search'")
    if isinstance(codes, str):
        codes = [codes]
    result = {"results": [_entry(normalize_code(c)) for c in codes or []]}
    if search:
        query = set(terms(search))
        ranked = sorted(
            ((len(query & set(terms(desc))), code) for code, (desc, _) in ICD10_TABLE.items()),
            key=lambda pair: (-pair[0], pair[1]),
        )
        result["search_matches"] = [_entry(code) for score, code in ranked[:5] if score > 0]
    return result


def check_member_eligibility(member_id: str, date_of_service: str | None = None) -> dict:
    member_id = member_id.strip().upper()
    if member_id in SLOW_MEMBERS:
        time.sleep(SLOW_SECONDS)
    dos = date.fromisoformat(date_of_service).isoformat() if date_of_service else date.today().isoformat()
    coverage = MEMBERS.get(member_id)
    if coverage is None:
        return {"member_id": member_id, "found": False, "eligible": False, "date_of_service": dos}
    start, end = coverage
    return {
        "member_id": member_id,
        "found": True,
        "plan": "Acme Health MA (mock)",
        "coverage_start": start,
        "coverage_end": end,
        "date_of_service": dos,
        "eligible": start <= dos <= end,
    }


TOOLS = {"icd10_lookup": icd10_lookup, "check_member_eligibility": check_member_eligibility}

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "icd10_lookup",
            "description": (
                "Look up ICD-10-CM codes in the reference table. Pass 'codes' to validate specific codes "
                "and/or 'search' with condition words to find candidate codes. Returns validity, "
                "description and CMS-HCC V28 category."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "codes": {"type": "array", "items": {"type": "string"}, "description": 'e.g. ["E11.22"]'},
                    "search": {"type": "string", "description": "e.g. 'type 2 diabetes chronic kidney disease'"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_member_eligibility",
            "description": "Check a member's Acme Health MA enrollment via the eligibility API.",
            "parameters": {
                "type": "object",
                "properties": {
                    "member_id": {"type": "string", "description": "e.g. MOCK-1001"},
                    "date_of_service": {"type": "string", "description": "YYYY-MM-DD, defaults to today"},
                },
                "required": ["member_id"],
            },
        },
    },
]


@dataclass
class ToolRecord:
    name: str
    arguments: dict
    status: str
    output: dict | None
    error: str | None
    latency_ms: float
    initiated_by: str

    def for_model(self) -> str:
        if self.status == "ok":
            return json.dumps({"status": "ok", "result": self.output})
        return json.dumps({"status": self.status, "error": self.error})


class ToolRunner:
    def __init__(self, timeout_s: float):
        self.timeout_s = timeout_s
        self._pool = ThreadPoolExecutor(max_workers=16, thread_name_prefix="tool")

    def run(self, name: str, arguments: str | dict, initiated_by: str = "model") -> ToolRecord:
        start = time.perf_counter()
        args: dict = {}

        def record(status: str, output: dict | None = None, error: str | None = None) -> ToolRecord:
            latency = round((time.perf_counter() - start) * 1000, 1)
            return ToolRecord(name, args, status, output, error, latency, initiated_by)

        try:
            parsed = json.loads(arguments or "{}") if isinstance(arguments, str) else arguments
            if not isinstance(parsed, dict):
                raise TypeError("arguments must be a JSON object")
            args = parsed
            if name not in TOOLS:
                raise KeyError(f"unknown tool '{name}'")
            return record("ok", self._pool.submit(TOOLS[name], **args).result(timeout=self.timeout_s))
        except FutureTimeout:
            return record("timeout", error=f"no response within {self.timeout_s}s")
        except Exception as exc:
            return record("error", error=f"{type(exc).__name__}: {exc}")
