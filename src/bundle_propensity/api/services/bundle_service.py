"""Service for generating real rule/model bundles and managing persisted Bundle Store items."""

from __future__ import annotations

from io import StringIO
from typing import Any

import pandas as pd

from bundle_propensity.api.services.decision_engine_service import DecisionEngineService
from bundle_propensity.api.services.recommendation_service import (
    load_association_rules,
    load_catalogue,
)
from bundle_propensity.db import BundleRepository, ValidationError, compute_bundle_signature
from bundle_propensity.pipeline.decision_engine import (
    parse_association_rules,
    select_rule_bundle_codes,
)


class BundleService:
    """Generates rule/model-grounded bundles and enforces real product/price validation."""

    def __init__(
        self,
        bundle_repo: BundleRepository,
        decision_service: DecisionEngineService,
    ):
        self.bundle_repo = bundle_repo
        self.decision_service = decision_service

    @staticmethod
    def _catalogue_map() -> dict[str, dict[str, Any]]:
        catalogue = load_catalogue()
        mapping: dict[str, dict[str, Any]] = {}
        for row in catalogue.itertuples(index=False):
            code = str(row.StockCode).strip()
            price = row.UnitPrice
            if pd.isna(price) or float(price) <= 0:
                continue
            mapping[code] = {
                "stock_code": code,
                "description": str(row.Description).strip() or code,
                "unit_price": float(price),
                "total_quantity_sold": int(row.TotalQuantitySold)
                if pd.notna(row.TotalQuantitySold)
                else 0,
            }
        return mapping

    def resolve_products(self, product_codes: list[str]) -> tuple[list[str], list[str], float]:
        """Validate product codes against the real product catalogue and compute real price."""
        clean_codes = [str(code).strip() for code in product_codes if str(code).strip()]
        if len(clean_codes) < 2:
            raise ValidationError("A bundle must contain at least 2 valid product codes.")
        if len(set(clean_codes)) != len(clean_codes):
            raise ValidationError("Duplicate product codes are not allowed in one bundle.")

        cat_map = self._catalogue_map()
        missing = [code for code in clean_codes if code not in cat_map]
        if missing:
            raise ValidationError(
                f"Unknown or unpriced product StockCode(s): {', '.join(missing)}. "
                "Only real priced catalogue items may be bundled."
            )

        names = [cat_map[code]["description"] for code in clean_codes]
        total_price = round(sum(cat_map[code]["unit_price"] for code in clean_codes), 2)
        return clean_codes, names, total_price

    def generate_candidates(
        self,
        *,
        customer_id: int | None = None,
        stock_code: str | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Generate bundle candidates strictly from real models and association rules."""
        if customer_id is not None:
            decision = self.decision_service.decide_for_customer(customer_id)
            if decision is None:
                return {
                    "mode": "customer",
                    "status": "not_found",
                    "message": f"Customer {customer_id} was not found in cleaned transactions.",
                    "suggestions": [],
                }
            if decision["decision"] != "Offer bundle" or not decision["bundle"]:
                return {
                    "mode": "customer",
                    "status": "no_offer",
                    "message": decision["decision_reason"],
                    "warnings": decision["evidence"]["warnings"],
                    "evidence": decision["evidence"],
                    "suggestions": [],
                }

            bundle = decision["bundle"]
            rule = decision["evidence"]["association_rule"] or {}
            items = bundle["items"]
            name = " + ".join(item["description"][:28] for item in items[:2])
            if len(items) > 2:
                name += f" (+{len(items) - 2})"
            suggestion = {
                "name": name,
                "product_codes": [item["stock_code"] for item in items],
                "product_names": [item["description"] for item in items],
                "bundle_price": bundle["bundle_price"],
                "description": decision["decision_reason"],
                "evidence": {
                    "support": rule.get("support"),
                    "confidence": rule.get("confidence"),
                    "lift": rule.get("lift"),
                    "model_score": bundle["bundle_score"],
                    "propensity_score": decision["evidence"]["model_scores"]["propensity_score"],
                    "source_customer_id": customer_id,
                    "antecedents": rule.get("antecedents", []),
                    "consequents": rule.get("consequents", []),
                },
            }
            return {
                "mode": "customer",
                "status": "ready",
                "message": decision["decision_reason"],
                "evidence": decision["evidence"],
                "suggestions": [suggestion],
            }

        rules_df = load_association_rules()
        parsed_rules = parse_association_rules(rules_df)
        cat_map = self._catalogue_map()
        clean_code = stock_code.strip() if stock_code else None

        if clean_code:
            matching_rules = [
                r
                for r in parsed_rules
                if clean_code in r["antecedent_set"] or clean_code in r["consequent_set"]
            ]
        else:
            matching_rules = parsed_rules

        matching_rules = sorted(
            matching_rules,
            key=lambda r: (r["lift"], r["confidence"], r["support"]),
            reverse=True,
        )

        suggestions: list[dict[str, Any]] = []
        seen_signatures: set[str] = set()
        for rule in matching_rules:
            codes = select_rule_bundle_codes(rule, {}, cat_map, max_items=3)
            if len(codes) < 2:
                continue
            signature = compute_bundle_signature(codes)
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)

            names = [cat_map[c]["description"] for c in codes]
            price = round(sum(cat_map[c]["unit_price"] for c in codes), 2)
            title = " + ".join(n[:28] for n in names[:2]) + (
                f" (+{len(names) - 2})" if len(names) > 2 else ""
            )
            suggestions.append(
                {
                    "name": title,
                    "product_codes": codes,
                    "product_names": names,
                    "bundle_price": price,
                    "description": (
                        f"Co-purchased in historical baskets with confidence "
                        f"{rule['confidence']:.1%}, lift {rule['lift']:.2f}, "
                        f"and support {rule['support']:.2%}."
                    ),
                    "evidence": {
                        "support": rule["support"],
                        "confidence": rule["confidence"],
                        "lift": rule["lift"],
                        "model_score": round(min(rule["confidence"], 1.0), 4),
                        "antecedents": list(rule["antecedents"]),
                        "consequents": list(rule["consequents"]),
                        "source_stock_code": clean_code,
                    },
                }
            )
            if len(suggestions) >= limit:
                break

        if not suggestions:
            msg = (
                f"No association rules found involving StockCode '{clean_code}'."
                if clean_code
                else "No association rules are available."
            )
            return {
                "mode": "product" if clean_code else "rules",
                "status": "empty",
                "message": msg,
                "suggestions": [],
            }

        return {
            "mode": "product" if clean_code else "rules",
            "status": "ready",
            "message": f"Found {len(suggestions)} rule-backed bundle suggestion(s).",
            "suggestions": suggestions,
        }

    def save_bundle(
        self,
        *,
        name: str,
        product_codes: list[str],
        description: str,
        discount_pct: float,
        evidence: dict[str, Any],
        actor: str,
        source_customer_id: int | None = None,
    ) -> dict[str, Any]:
        clean_codes, names, real_price = self.resolve_products(product_codes)
        merged_evidence = dict(evidence or {})
        if source_customer_id is not None:
            merged_evidence["source_customer_id"] = source_customer_id
        return self.bundle_repo.create_bundle(
            name=name,
            product_codes=clean_codes,
            product_names=names,
            description=description,
            evidence=merged_evidence,
            discount_pct=discount_pct,
            bundle_price=real_price,
            status="draft",
            actor=actor,
        )

    def list_bundles(
        self,
        *,
        status: str | None = None,
        search: str | None = None,
        min_discount: float | None = None,
        max_discount: float | None = None,
        limit: int = 100,
        skip: int = 0,
    ) -> list[dict[str, Any]]:
        rows = self.bundle_repo.list_bundles(status=status, search=search, limit=limit, skip=skip)
        if min_discount is not None:
            rows = [r for r in rows if float(r.get("discount_pct", 0.0)) >= min_discount]
        if max_discount is not None:
            rows = [r for r in rows if float(r.get("discount_pct", 0.0)) <= max_discount]
        return rows

    def update_bundle(
        self,
        bundle_id: str,
        *,
        actor: str,
        name: str | None = None,
        description: str | None = None,
        discount_pct: float | None = None,
        product_codes: list[str] | None = None,
    ) -> dict[str, Any]:
        clean_codes = None
        names = None
        real_price = None
        if product_codes is not None:
            clean_codes, names, real_price = self.resolve_products(product_codes)

        return self.bundle_repo.update_bundle(
            bundle_id,
            actor=actor,
            name=name,
            description=description,
            discount_pct=discount_pct,
            product_codes=clean_codes,
            product_names=names,
            bundle_price=real_price,
        )

    def export_csv(
        self,
        *,
        status: str | None = None,
        search: str | None = None,
    ) -> str:
        rows = self.list_bundles(status=status, search=search, limit=1000)
        buffer = StringIO()
        if not rows:
            buffer.write(
                "bundle_id,name,status,product_codes,product_names,bundle_price,"
                "discount_pct,discounted_price,support,confidence,lift,model_score,"
                "created_by,created_at,updated_at\n"
            )
            return buffer.getvalue()

        flat = []
        for row in rows:
            ev = row.get("evidence") or {}
            flat.append(
                {
                    "bundle_id": row["bundle_id"],
                    "name": row["name"],
                    "status": row["status"],
                    "product_codes": "|".join(row.get("product_codes", [])),
                    "product_names": " | ".join(row.get("product_names", [])),
                    "bundle_price": row["bundle_price"],
                    "discount_pct": row["discount_pct"],
                    "discounted_price": row["discounted_price"],
                    "support": ev.get("support"),
                    "confidence": ev.get("confidence"),
                    "lift": ev.get("lift"),
                    "model_score": ev.get("model_score"),
                    "created_by": row["created_by"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
            )
        pd.DataFrame(flat).to_csv(buffer, index=False)
        return buffer.getvalue()
