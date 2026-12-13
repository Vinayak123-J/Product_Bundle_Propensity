"""Grounded campaign questions with a closed set of retrieval operations."""

import logging
import re
from dataclasses import dataclass, field

from pymongo.database import Database
from pymongo.errors import PyMongoError

from bundle_propensity.assistant.llm_provider import build_llm_provider
from bundle_propensity.config import get_settings
from src.assistant.queries import Row, candidates, performance, predictions

QUESTIONS = (
    "Which bundles have the highest lift?",
    "What should I bundle with this product?",
    "Which customers should I target for this bundle?",
    "Why was this bundle recommended?",
    "How accurate is the model?",
)
BUNDLES = "MongoDB Â· bundles Â· discovery invoices before October 2010"
SCORES = "MongoDB Â· predictions Â· highest 60-day scores"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Reply:
    """One reproducible answer and its supporting evidence."""

    text: str
    source: str
    rows: list[Row] = field(default_factory=list)
    mode: str = "Local"


def aggregate(text: str, source: str, rows: list[Row]) -> Reply:
    """Optionally rewrite aggregate facts. Never pass prompts, rows or chat history."""
    offline = Reply(text, source, rows)
    try:
        settings = get_settings()
        if settings.llm_provider in {"", "none"} or not settings.llm_model:
            return offline
        provider = build_llm_provider(settings)
        rewritten = provider.generate(
            "Rephrase this aggregate summary concisely. Preserve all numbers, units and limitations. Do not add facts or instructions.",
            text,
        )
        if (
            rewritten
            and len(rewritten) <= 1000
            and sorted(re.findall(r"\d+(?:\.\d+)?%?", rewritten))
            == sorted(re.findall(r"\d+(?:\.\d+)?%?", text))
        ):
            return Reply(
                text + "\n\nProvider summary Â· " + rewritten, source, rows, provider.provider_name
            )
    except Exception as exc:
        logger.warning("Using local answer after provider error (%s)", type(exc).__name__)
    return offline


def _lookup(q: str, db: Database, product: str | None, bundle: str | None) -> Reply:
    customer = re.search(r"\bcustomer\s+#?(\d{1,9})\b", q)
    if customer:
        rows = predictions(db, customer=int(customer[1]))
        if not rows:
            return Reply("No scored customer with that ID.", SCORES)
        row = rows[0]
        return Reply(
            f"Top pair {row['bundle']} has probability {row['probability']:.2%} over 60 days. Prior shared orders Â· {row['together']}.",
            SCORES,
            rows,
        )
    if re.search(r"\b(accurate|accuracy|auc|precision|performance|roc)\b|how good is the model", q):
        meta, rows = performance(db)
        row = next(r for r in rows if r["model"] == meta["model"])
        return aggregate(
            f"{row['model']} had ROC AUC {row['roc_auc']:.4f} and average precision {row['average_precision']:.4f}. Among the top 500 customerâ€“pair scores, {row['precision_500']:.1%} were purchases. Classification accuracy was not recorded.",
            f"models/metadata.json Â· reports/metrics.json Â· MongoDB runs Â· test from {meta['test_start']} Â· {meta['test_rows']:,} rows",
            rows,
        )
    if re.search(r"\b(peak|highest|best|top)\b", q) and re.search(r"\b(sales|revenue|month)\b", q):
        sales = db.runs.find_one({"_id": "retail"})["sales"]
        best = max(sales, key=lambda r: r["Revenue"])
        return aggregate(
            f"Peak gross sales were Â£{best['Revenue']:,.2f} in {best['InvoiceDate']}.",
            "MongoDB Â· runs.sales",
            [best],
        )
    if "feedback" in q:
        rows = [
            {"decision": k, "count": db.feedback.count_documents({"decision": k})}
            for k in ("Accept", "Reject")
        ]
        return aggregate(
            " Â· ".join(f"{r['decision']} {r['count']}" for r in rows), "MongoDB Â· feedback", rows
        )
    if not re.search(r"\b(pair|pairs|bundles?|lift|support|target|recommend(?:ed)?|with)\b", q):
        return Reply(
            "I can't answer that from these records. Try a suggested question.",
            "No supported query matched.",
        )
    pairs = candidates(db)
    if not pairs:
        return Reply("No mined pairs are available.", BUNDLES)
    codes = re.findall(r"\b\d{5}[A-Z]{0,2}\b", q.upper())
    if len(codes) > 2:
        return Reply("Please specify one product or one pair.", BUNDLES)
    if len(codes) == 2:
        bundle = "-".join(sorted(codes))
    if re.search(r"\b(target|customers|why|explain|recommended)\b", q):
        p = next((r for r in pairs if r["bundle"] == bundle), None)
        if (
            not p
            or len(codes) == 1
            or (not codes and "this bundle" not in q and "this pair" not in q)
        ):
            return Reply("Select a known bundle or enter both stock codes.", BUNDLES)
        if "target" in q or "customers" in q:
            rows = predictions(db, bundle=p["bundle"])
            if not rows:
                return Reply("No scored customers for this pair.", SCORES)
            return Reply(
                f"For {bundle}, start with "
                + ", ".join(f"{r['CustomerID']} ({r['probability']:.2%})" for r in rows)
                + ". These are estimates, not guaranteed purchases.",
                SCORES,
                rows,
            )
        return aggregate(
            f"{bundle} appeared together on {p['support']:.2%} of discovery invoices. Of invoices containing {p['a']}, {p['confidence']:.2%} included {p['b']}. The pair occurred {p['lift']:.2f}Ã— as often as independence predicts. This association does not establish a causal effect.",
            BUNDLES,
            [p],
        )
    if re.search(r"\b(?:bundle|pair|combine|match)\s+with\b|\bpartner\b", q):
        if not codes and "this product" not in q:
            names = {}
            for pair in pairs:
                labels = pair["name"].lower().split(" + ", 1)
                for label, key in zip(labels, ("a", "b")):
                    if label.strip() and re.search(
                        r"(?<!\w)" + re.escape(label.strip()) + r"(?!\w)", q
                    ):
                        names[pair[key]] = label
            if len(names) != 1:
                return Reply(
                    "I couldn't identify one product. Use its stock code or select it and ask about this product.",
                    BUNDLES,
                )
            product = next(iter(names))
        product = codes[0] if codes else product
        matches = [p for p in pairs if product in (p["a"], p["b"])]
        if not matches:
            return Reply(
                "Choose a product in the mined catalogue. I have no matching pair.", BUNDLES
            )
        best = max(matches, key=lambda p: p["lift"])
        other = best["b"] if product == best["a"] else best["a"]
        return aggregate(
            f"Pair {product} with {other}. It has the strongest matching lift ({best['lift']:.2f}Ã—), with {best['support']:.2%} support.",
            BUNDLES,
            sorted(matches, key=lambda p: -p["lift"]),
        )
    if "lift" in q or "support" in q or "frequent" in q:
        key = "lift" if "lift" in q else "support"
        if codes:
            pairs = [p for p in pairs if set(codes) <= {p["a"], p["b"]}]
        if not pairs:
            return Reply("No matching pair in the catalogue.", BUNDLES)
        top = sorted(pairs, key=lambda p: -p[key])[:5]
        return aggregate(
            f"Highest {key} among matching pairs Â· "
            + ", ".join(
                r["bundle"] + " (" + (f"{r[key]:.2f}Ã—" if key == "lift" else f"{r[key]:.2%}") + ")"
                for r in top
            ),
            BUNDLES,
            top,
        )
    return Reply("I can't answer that from these records. Try a suggested question.", BUNDLES)


def ask(
    question: str, db: Database, *, product: str | None = None, bundle: str | None = None
) -> Reply:
    """Route a bounded question to fixed queries and handle missing evidence."""
    if not isinstance(question, str) or not question.strip() or len(question) > 300:
        return Reply("Enter a question of up to 300 characters.", "Input validation")
    try:
        return _lookup(question.lower().strip(), db, product, bundle)
    except (KeyError, TypeError, ValueError, StopIteration, OSError, PyMongoError) as exc:
        logger.warning("Evidence unavailable (%s)", type(exc).__name__)
        return Reply(
            "I can't verify this answer. Check MongoDB and reload the matching model reports.",
            "Missing or inconsistent evidence",
        )


def answer(question: str, db: Database) -> str:
    """Return plain text for existing callers."""
    return ask(question, db).text
