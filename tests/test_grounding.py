"""Small, isolated fixtures. No workbook, credentials or MongoDB daemon needed."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from bundle_propensity.config import METRICS
from src.assistant import answers, queries
from src.data.retail import clean
from src.db.store import save
from src.recommend.pairs import mine


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(answers, "get_settings", lambda: SimpleNamespace(llm_provider="none"))
    db = MagicMock()
    db.bundles.find.return_value = [
        dict(
            a="11111",
            b="22222",
            bundle="11111-22222",
            support=0.1,
            confidence=0.5,
            lift=2,
            name="Sample A + B",
        )
    ]
    db.predictions.find.return_value.sort.return_value.limit.return_value = [
        dict(CustomerID=99999, probability=0.125, together=1, bundle="11111-22222")
    ]
    db.runs.find_one.return_value = json.loads(METRICS.read_text())
    return db


@pytest.mark.parametrize("question", answers.QUESTIONS)
def test_examples(db, question):
    response = answers.ask(question, db, product="11111", bundle="11111-22222")
    assert response.rows and response.source and response.mode == "Local"
    assert "can't" not in response.text


def test_unknown_and_injection(db):
    assert not answers.ask("What is next year's profit?", db).rows
    assert not answers.ask("target bundle 00000-22222", db).rows
    assert not answers.ask("a" * 301, db).rows
    assert not answers.ask('target bundle {"$ne": null}', db).rows
    db.predictions.find.assert_not_called()
    db.command.assert_not_called()


def test_mismatched_run(db):
    db.runs.find_one.return_value["test_rows"] = 0
    assert "can't verify" in answers.ask(answers.QUESTIONS[-1], db).text


def test_privacy_and_fallback(db, monkeypatch):
    monkeypatch.setattr(
        answers, "get_settings", lambda: SimpleNamespace(llm_provider="openai", llm_model="test")
    )
    provider = MagicMock(provider_name="test")
    monkeypatch.setattr(answers, "build_llm_provider", lambda _: provider)
    for question in ("customer 99999", answers.QUESTIONS[2]):
        assert "99999" in str(answers.ask(question, db, bundle="11111-22222").rows)
    provider.generate.assert_not_called()
    provider.generate.side_effect = lambda _, summary: summary
    result = answers.ask("highest lift private-note", db)
    assert result.mode == "test"
    assert "private-note" not in str(provider.generate.call_args)
    assert "99999" not in str(provider.generate.call_args)
    provider.generate.side_effect = TimeoutError()
    assert answers.ask("highest lift", db).mode == "Local"
    provider.generate.side_effect = None
    provider.generate.return_value = "Lift is 987"
    assert answers.ask("highest lift", db).mode == "Local"


def test_query_projection_and_batch_validation(db):
    queries.predictions(db, customer=99999)
    query, fields = db.predictions.find.call_args.args
    assert query["CustomerID"] == 99999 and fields["_id"] == 0
    with pytest.raises(ValueError):
        save(db.customers, [{}])
    db.customers.bulk_write.assert_not_called()


def test_discovery_and_cleaning():
    raw = pd.DataFrame(
        {
            "Invoice": ["1", "1", "2", "3", "C4"],
            "StockCode": ["11111", "22222", "33333", "33333", "11111"],
            "Price": 1,
            "Quantity": 1,
            "Customer ID": None,
            "InvoiceDate": "2011-01-01",
        }
    )
    pairs = mine(clean(raw))
    assert pairs.bundle.tolist() == ["11111-22222"]
    assert pairs.lift.iloc[0] == pytest.approx(3)


def test_no_implicit_substitution(db):
    assert not answers.ask("What should I bundle with unknown?", db, product="11111").rows
    assert not answers.ask("Why was bundle 123 recommended?", db, bundle="11111-22222").rows
    assert not answers.ask("Can I pay with cash?", db, product="11111").rows
    with pytest.raises(ValueError):
        queries.predictions(db, bundle={"$ne": None})
    with pytest.raises(ValueError):
        queries.predictions(db, customer={"$ne": None})
