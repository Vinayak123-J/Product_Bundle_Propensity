"""Grounded AI Assistant service orchestrating tool calls, LLM phrasing, and chat history."""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any

from bundle_propensity.assistant.llm_provider import LLMProvider, build_llm_provider
from bundle_propensity.assistant.tools import AssistantToolkit
from bundle_propensity.config import Settings, get_settings
from bundle_propensity.db import ChatHistoryRepository, DatabaseUnavailableError

SYSTEM_PROMPT = (
    "You are a helpful retail bundle merchandising assistant. Explain bundles in plain, "
    "friendly language: (1) what is in the bundle, (2) who it suits, and (3) why it is "
    "suggested using the real numbers provided. STRICT RULES: Use ONLY the JSON facts "
    "given in this message. Never invent products, prices, customers, metrics, or "
    "recommendations. If data is missing or a 'No offer' decision was made, say so clearly."
)

_FORBIDDEN_MUTATION_RE = re.compile(
    r"\b(approve|archive|delete|remove|drop|retrain|re-train|train\s+model)\b",
    re.IGNORECASE,
)
_CUSTOMER_ID_RE = re.compile(r"(?:customer|cust|client)\s*(?:id|#|:)?\s*(\d{3,8})\b", re.IGNORECASE)
_STOCK_CODE_RE = re.compile(r"\b([0-9]{4,5}[A-Za-z]?)\b")
_DISCOUNT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def _format_customer_recommendation_text(fact: dict[str, Any]) -> str:
    cid = fact["customer_id"]
    if not fact.get("available"):
        return f"I could not find data for customer {cid}: {fact.get('missing_reason', 'Customer not found.')}"

    hist = fact["evidence"]["customer_history"]
    scores = fact["evidence"]["model_scores"]
    rule = fact["evidence"].get("association_rule")

    if fact["decision"] != "Offer bundle" or not fact.get("bundle"):
        warnings = fact["evidence"].get("warnings", [])
        warn_text = " ".join(warnings) if warnings else fact.get("decision_reason", "")
        return (
            f"**No bundle offer recommended for Customer {cid}.**\n\n"
            f"- **Customer profile:** {hist['total_orders']} order(s), "
            f"${hist['total_spending']:,.2f} total spend, last active {hist['days_since_last_order']} day(s) ago.\n"
            f"- **Why no offer:** {warn_text}"
        )

    bundle = fact["bundle"]
    item_lines = "\n".join(
        f"- **{item['description']}** (`{item['stock_code']}`) â€” ${item['unit_price']:.2f}"
        for item in bundle["items"]
    )
    rule_line = (
        f"historical baskets pair these items with **{rule['confidence']:.1%} confidence** "
        f"(lift **{rule['lift']:.2f}**, support **{rule['support']:.2%}**)"
        if rule
        else "ranked by customer and product history"
    )
    return (
        f"Here is a bundle suggestion for **Customer {cid}**:\n\n"
        f"**What's in the bundle (${bundle['bundle_price']:.2f} catalogue total):**\n{item_lines}\n\n"
        f"**Who it suits:** Customer {cid} has placed **{hist['total_orders']} orders** "
        f"(${hist['total_spending']:,.2f} total spend) with a **{scores['propensity_tier'].lower()} bundle propensity "
        f"({scores['propensity_score']:.1%})**.\n\n"
        f"**Why it is suggested:** {rule_line}, and the 30-day recommender scores these items at "
        f"**{bundle['mean_item_probability']:.1%}** average purchase probability."
    )


def _format_bundles_text(fact: dict[str, Any]) -> str:
    if not fact.get("available"):
        return f"I cannot view saved bundles right now: {fact.get('missing_reason', 'Database unavailable.')}"
    bundles = fact.get("bundles", [])
    status_label = fact.get("status_filter", "saved")
    if not bundles:
        return f"There are currently no **{status_label}** bundles in the Bundle Store."

    lines = [f"Found **{len(bundles)}** {status_label} bundle(s):"]
    for b in bundles:
        ev = b.get("evidence") or {}
        parts = []
        if ev.get("confidence") is not None:
            parts.append(f"confidence {ev['confidence']:.1%}")
        if ev.get("lift") is not None:
            parts.append(f"lift {ev['lift']:.2f}")
        ev_txt = f" ({', '.join(parts)})" if parts else ""
        items = ", ".join(f"{n} [{c}]" for c, n in zip(b["product_codes"], b["product_names"]))
        lines.append(
            f"- **{b['name']}** (`{b['status']}`) â€” ${b['discounted_price']:.2f} "
            f"({b['discount_pct']:.0f}% off ${b['bundle_price']:.2f}): {items}{ev_txt}"
        )
    return "\n".join(lines)


def _format_co_purchase_text(fact: dict[str, Any]) -> str:
    if not fact.get("available"):
        return f"Association rules are unavailable: {fact.get('missing_reason', 'Missing rules file.')}"
    if fact.get("suggestions"):
        lines = ["Here are the strongest co-purchased product bundles from real basket rules:"]
        for s in fact["suggestions"]:
            ev = s["evidence"]
            items = ", ".join(
                f"{n} (`{c}`)" for c, n in zip(s["product_codes"], s["product_names"])
            )
            lines.append(
                f"- **{s['name']}** (${s['bundle_price']:.2f}): {items} â€” "
                f"confidence **{ev['confidence']:.1%}**, lift **{ev['lift']:.2f}**, support **{ev['support']:.2%}**."
            )
        return "\n".join(lines)

    rules = fact.get("rules", [])
    if not rules:
        return "No matching co-purchase rules were found."
    lines = ["Top co-purchased product pairings:"]
    for r in rules:
        lines.append(
            f"- {', '.join(r['antecedent_names'])} â†’ {', '.join(r['consequent_names'])} "
            f"(confidence {float(r['confidence']):.1%}, lift {float(r['lift']):.2f}, support {float(r['support']):.2%})"
        )
    return "\n".join(lines)


def _format_model_quality_text(fact: dict[str, Any]) -> str:
    if not fact.get("available"):
        return "Model evaluation reports are missing. Run the ML pipeline first."
    parts: list[str] = []
    pm = fact.get("propensity_metrics") or {}
    if pm and all(pm.get(key) is not None for key in ("roc_auc", "f1", "precision", "recall")):
        parts.append(
            f"**Bundle Propensity Classifier ({pm.get('best_model', 'Unknown')}):** "
            f"ROC-AUC **{pm.get('roc_auc', 0):.4f}**, F1 **{pm.get('f1', 0):.4f}**, "
            f"Precision **{pm.get('precision', 0):.4f}**, Recall **{pm.get('recall', 0):.4f}** "
            f"(temporal cutoff {pm.get('temporal_cutoff', 'N/A')})."
        )
    rm = fact.get("recommender_metrics") or {}
    if rm and rm.get("roc_auc") is not None:
        parts.append(
            f"**30-Day Product Recommender ({rm.get('model', 'HistGradientBoostingClassifier')}):** "
            f"weighted holdout ROC-AUC **{rm.get('roc_auc', 0):.4f}** "
            f"from {rm.get('temporal_test_start', 'N/A')}."
        )
    bt = fact.get("backtest") or {}
    if bt and bt.get("strategies"):
        win = bt["backtest_window"]
        strat_lines = [
            f"- **{s['strategy']}**: precision {s['precision']:.1%}, multi-item precision {s['multi_item_precision']:.1%}, "
            f"hit rate {s['hit_rate']:.1%}, coverage {s['coverage']:.1%}"
            for s in bt["strategies"]
        ]
        parts.append(
            f"**Decision Engine Unseen Backtest ({win['backtest_start']} to {win['backtest_end']}, "
            f"{win['evaluated_active_customers']:,} customers):**\n" + "\n".join(strat_lines)
        )
    if fact.get("missing_items"):
        parts.append(f"Missing reports: {', '.join(fact['missing_items'])}.")
    return "\n\n".join(parts)


class AssistantService:
    """Handles grounded assistant Q&A, chat history, and confirmation-gated draft saves."""

    def __init__(
        self,
        *,
        toolkit: AssistantToolkit,
        chat_repo: ChatHistoryRepository,
        settings: Settings | None = None,
        llm_provider: LLMProvider | None = None,
    ):
        self.toolkit = toolkit
        self.chat_repo = chat_repo
        self.settings = settings or get_settings()
        self.llm = llm_provider or build_llm_provider(self.settings)

    def _safe_append_chat(
        self,
        *,
        username: str,
        session_id: str,
        role: str,
        content: str,
        evidence_used: Any = None,
    ) -> None:
        if not self.chat_repo.store.is_connected:
            return
        try:
            self.chat_repo.append_message(
                username=username,
                session_id=session_id,
                role=role,
                content=content,
                evidence_used=evidence_used,
            )
        except DatabaseUnavailableError:
            return

    def _last_customer_from_history(self, username: str, session_id: str) -> int | None:
        if not self.chat_repo.store.is_connected:
            return None
        try:
            messages = self.chat_repo.get_session_messages(
                username=username, session_id=session_id, limit=20
            )
        except DatabaseUnavailableError:
            return None
        for msg in reversed(messages):
            for ev in msg.get("evidence_used") or []:
                if isinstance(ev, dict) and ev.get("customer_id"):
                    return int(ev["customer_id"])
                if isinstance(ev, dict) and ev.get("bundles"):
                    for b in ev["bundles"]:
                        if (b.get("evidence") or {}).get("source_customer_id"):
                            return int(b["evidence"]["source_customer_id"])
        return None

    def _polish_with_llm(self, fact: dict[str, Any], fallback_text: str) -> tuple[str, str]:
        """Only the fixed aggregate quality summary may leave this process."""
        if fact.get("tool") == "get_model_quality" and fact.get("available"):
            try:
                reply = self.llm.generate(SYSTEM_PROMPT, fallback_text)
                if reply:
                    return reply, self.llm.provider_name
            except Exception as exc:
                logging.getLogger(__name__).warning("Provider unavailable (%s)", type(exc).__name__)
        return fallback_text, "deterministic_fallback"

    def chat(
        self,
        *,
        username: str,
        message: str,
        session_id: str | None = None,
        confirm_draft: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        sid = (session_id or "").strip() or uuid.uuid4().hex[:12]
        clean_msg = message.strip()

        if confirm_draft is not None:
            self._safe_append_chat(
                username=username,
                session_id=sid,
                role="user",
                content=clean_msg
                or f"Confirm saving draft bundle '{confirm_draft.get('name', '')}'",
            )
            save_res = self.toolkit.save_confirmed_draft(
                draft_payload=confirm_draft,
                actor=username,
            )
            if save_res["saved"]:
                b = save_res["bundle"]
                reply = (
                    f"Saved draft bundle **{b['name']}** (ID: `{b['bundle_id']}`) at "
                    f"**${b['discounted_price']:.2f}** ({b['discount_pct']:.0f}% off). "
                    "An admin can review and approve it in **Manage Bundles**."
                )
                evidence = [{"tool": "save_confirmed_draft", "bundle": b}]
                saved_bundle = b
            else:
                reply = f"Could not save draft bundle: {save_res['error']}"
                evidence = [{"tool": "save_confirmed_draft", "error": save_res["error"]}]
                saved_bundle = None

            self._safe_append_chat(
                username=username,
                session_id=sid,
                role="assistant",
                content=reply,
                evidence_used=evidence,
            )
            return {
                "session_id": sid,
                "reply": reply,
                "evidence_used": evidence,
                "pending_draft": None,
                "saved_bundle": saved_bundle,
                "provider_used": "deterministic_tool",
            }

        self._safe_append_chat(username=username, session_id=sid, role="user", content=clean_msg)

        # Guardrail: forbid approve, delete, archive, or model retraining
        if _FORBIDDEN_MUTATION_RE.search(clean_msg):
            reply = (
                "I have read-only access to analytics, recommendations, and the Bundle Store "
                "(and can only save a new **draft** after you explicitly confirm). "
                "I cannot approve, archive, delete bundles, or retrain models â€” please use **Manage Bundles** "
                "as an admin or the ML pipeline CLI."
            )
            self._safe_append_chat(
                username=username, session_id=sid, role="assistant", content=reply, evidence_used=[]
            )
            return {
                "session_id": sid,
                "reply": reply,
                "evidence_used": [],
                "pending_draft": None,
                "saved_bundle": None,
                "provider_used": "guardrail",
            }

        lower = clean_msg.lower()
        customer_match = _CUSTOMER_ID_RE.search(clean_msg)
        customer_id = int(customer_match.group(1)) if customer_match else None

        # Draft proposal (never writes without explicit confirmation)
        if any(kw in lower for kw in ("save", "draft", "create bundle")):
            if customer_id is None:
                customer_id = self._last_customer_from_history(username, sid)
            discount_match = _DISCOUNT_RE.search(clean_msg)
            discount_pct = float(discount_match.group(1)) if discount_match else 10.0
            stock_match = _STOCK_CODE_RE.search(clean_msg) if customer_id is None else None
            stock_code = stock_match.group(1) if stock_match else None

            proposal = self.toolkit.prepare_draft_from_customer_or_rule(
                customer_id=customer_id,
                stock_code=stock_code,
                discount_pct=min(max(discount_pct, 0.0), 100.0),
            )
            if not proposal["available"]:
                reply = f"I couldn't prepare a draft bundle: {proposal['message']}"
                evidence = [
                    {"tool": "prepare_draft", "available": False, "reason": proposal["message"]}
                ]
                pending = None
            else:
                draft = proposal["draft_payload"]
                items_str = ", ".join(
                    f"{n} (`{c}`)" for c, n in zip(draft["product_codes"], draft["product_names"])
                )
                reply = (
                    f"I prepared a draft bundle proposal (not saved yet â€” please confirm below):\n\n"
                    f"- **Name:** {draft['name']}\n"
                    f"- **Items:** {items_str}\n"
                    f"- **Catalogue price:** ${draft['bundle_price']:.2f} "
                    f"(proposed **{draft['discount_pct']:.0f}%** discount)\n"
                    f"- **Why:** {draft['description']}"
                )
                evidence = [{"tool": "prepare_draft", "draft_payload": draft}]
                pending = draft

            self._safe_append_chat(
                username=username,
                session_id=sid,
                role="assistant",
                content=reply,
                evidence_used=evidence,
            )
            return {
                "session_id": sid,
                "reply": reply,
                "evidence_used": evidence,
                "pending_draft": pending,
                "saved_bundle": None,
                "provider_used": "deterministic_tool",
            }

        # Customer recommendation or follow-up "Why this bundle?"
        if customer_id is not None or ("why" in lower and "bundle" in lower):
            target_cid = customer_id or self._last_customer_from_history(username, sid)
            if target_cid is not None:
                fact = self.toolkit.recommend_for_customer(target_cid)
                fallback = _format_customer_recommendation_text(fact)
                reply, provider_used = self._polish_with_llm(fact, fallback)
                self._safe_append_chat(
                    username=username,
                    session_id=sid,
                    role="assistant",
                    content=reply,
                    evidence_used=[fact],
                )
                return {
                    "session_id": sid,
                    "reply": reply,
                    "evidence_used": [fact],
                    "pending_draft": None,
                    "saved_bundle": None,
                    "provider_used": provider_used,
                }
            # Fallback to explaining saved bundles if no customer in context
            fact = self.toolkit.list_saved_bundles(status=None, limit=5)
            fallback = _format_bundles_text(fact)
            reply, provider_used = self._polish_with_llm(fact, fallback)
            self._safe_append_chat(
                username=username,
                session_id=sid,
                role="assistant",
                content=reply,
                evidence_used=[fact],
            )
            return {
                "session_id": sid,
                "reply": reply,
                "evidence_used": [fact],
                "pending_draft": None,
                "saved_bundle": None,
                "provider_used": provider_used,
            }

        # Approved / draft / saved bundles listing
        if "bundle" in lower and any(
            kw in lower
            for kw in ("approved", "draft", "archived", "store", "saved", "show", "list")
        ):
            status_filter: str | None = "approved"
            if "draft" in lower:
                status_filter = "draft"
            elif "archived" in lower:
                status_filter = "archived"
            elif "all" in lower:
                status_filter = None
            fact = self.toolkit.list_saved_bundles(status=status_filter, limit=10)
            fallback = _format_bundles_text(fact)
            reply, provider_used = self._polish_with_llm(fact, fallback)
            self._safe_append_chat(
                username=username,
                session_id=sid,
                role="assistant",
                content=reply,
                evidence_used=[fact],
            )
            return {
                "session_id": sid,
                "reply": reply,
                "evidence_used": [fact],
                "pending_draft": None,
                "saved_bundle": None,
                "provider_used": provider_used,
            }

        # Model evaluation / backtest / accuracy
        if any(
            kw in lower
            for kw in ("model", "good", "accuracy", "roc", "auc", "metric", "backtest", "proof")
        ):
            fact = self.toolkit.get_model_quality()
            fallback = _format_model_quality_text(fact)
            reply, provider_used = self._polish_with_llm(fact, fallback)
            self._safe_append_chat(
                username=username,
                session_id=sid,
                role="assistant",
                content=reply,
                evidence_used=[fact],
            )
            return {
                "session_id": sid,
                "reply": reply,
                "evidence_used": [fact],
                "pending_draft": None,
                "saved_bundle": None,
                "provider_used": provider_used,
            }

        # Co-purchased products / association rules
        stock_match = _STOCK_CODE_RE.search(clean_msg)
        stock_code = stock_match.group(1) if stock_match else None
        if stock_code or any(
            kw in lower for kw in ("together", "pair", "rule", "bought", "product", "recommend")
        ):
            fact = self.toolkit.get_co_purchased_products(stock_code=stock_code, limit=5)
            fallback = _format_co_purchase_text(fact)
            reply, provider_used = self._polish_with_llm(fact, fallback)
            self._safe_append_chat(
                username=username,
                session_id=sid,
                role="assistant",
                content=reply,
                evidence_used=[fact],
            )
            return {
                "session_id": sid,
                "reply": reply,
                "evidence_used": [fact],
                "pending_draft": None,
                "saved_bundle": None,
                "provider_used": provider_used,
            }

        # Default helpful guidance backed by real model & store summary
        bundles_fact = self.toolkit.list_saved_bundles(status="approved", limit=3)
        rules_fact = self.toolkit.get_co_purchased_products(limit=3)
        reply = (
            "I can help you explore real bundle recommendations and store offers. Try asking:\n"
            '- **"Suggest a bundle for customer 17841"**\n'
            '- **"Which products are bought together?"**\n'
            '- **"Show approved bundles"**\n'
            '- **"How good is the model?"**\n'
            '- **"Save a draft bundle for customer 17841"** (I will ask you to confirm first)'
        )
        evidence = [bundles_fact, rules_fact]
        self._safe_append_chat(
            username=username,
            session_id=sid,
            role="assistant",
            content=reply,
            evidence_used=evidence,
        )
        return {
            "session_id": sid,
            "reply": reply,
            "evidence_used": evidence,
            "pending_draft": None,
            "saved_bundle": None,
            "provider_used": "deterministic_fallback",
        }
