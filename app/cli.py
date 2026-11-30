import argparse
import dataclasses
import json

from .agent import build_service
from .config import Settings
from .schema import QueryRequest


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the grounded QA service a question.")
    parser.add_argument("query")
    parser.add_argument("--member-id")
    parser.add_argument("--backend", choices=["offline", "openai"])
    parser.add_argument("--prompt", choices=["v1", "v2", "v3"])
    args = parser.parse_args()
    settings = Settings.from_env()
    overrides = {k: v for k, v in {"llm_backend": args.backend, "prompt_version": args.prompt}.items() if v}
    service = build_service(dataclasses.replace(settings, **overrides))
    response = service.answer(QueryRequest(query=args.query, member_id=args.member_id))
    print(json.dumps(response.model_dump(), indent=2))


if __name__ == "__main__":
    main()
