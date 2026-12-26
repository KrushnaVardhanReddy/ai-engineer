"""Complexity-based model routing, document-level RBAC, and redacted audit logging.

Run with:
    python3 06-evals-security-system-design/model_router_and_rbac.py
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


@dataclass(frozen=True)
class Document:
    doc_id: str
    allowed_roles: frozenset[str]
    text: str


def route_model(query: str) -> str:
    """Route simple queries to a fast/cheap model and complex ones to a reasoning model."""
    complex_markers = ("compare", "root cause", "architecture", "tradeoff", "analyze")
    if len(query.split()) > 25 or any(m in query.lower() for m in complex_markers):
        return "reasoning-tier-model"
    return "fast-tier-model"


def filter_docs_by_rbac(docs: list[Document], user_roles: set[str]) -> list[Document]:
    """Enforce document-level access control before context injection."""
    return [doc for doc in docs if doc.allowed_roles & user_roles]


def redact_pii(text: str) -> str:
    return EMAIL_RE.sub("[REDACTED_EMAIL]", text)


def emit_audit_log(user_id: str, model: str, query: str, doc_ids: list[str]) -> str:
    record = {
        "user_id": user_id,
        "model": model,
        "query_redacted": redact_pii(query),
        "retrieved_doc_ids": doc_ids,
    }
    return json.dumps(record)


def main() -> None:
    corpus = [
        Document("doc-public", frozenset({"employee", "contractor"}), "Office hours are 9-5."),
        Document("doc-hr", frozenset({"hr_admin"}), "Salary bands for 2026."),
    ]
    user_roles = {"employee"}
    query = "Compare our onboarding architecture tradeoffs; contact alice@example.com."

    model = route_model(query)
    allowed_docs = filter_docs_by_rbac(corpus, user_roles)
    audit_line = emit_audit_log(
        user_id="usr_42",
        model=model,
        query=query,
        doc_ids=[d.doc_id for d in allowed_docs],
    )
    print(f"Selected model: {model}")
    print(f"Allowed docs: {[d.doc_id for d in allowed_docs]}")
    print(f"Audit log: {audit_line}")


if __name__ == "__main__":
    main()
