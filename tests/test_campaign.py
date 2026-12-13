import unittest
from unittest.mock import patch, MagicMock
import pandas as pd
from src.data.retail import clean
from src.features.snapshot import snapshot, score
from src.db.store import connect, save
from src.assistant.answers import answer
import joblib


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.d = pd.DataFrame(
            [
                ("1", "11111", 1, 2, 1, "2011-01-01"),
                ("2", "22222", 1, 2, 1, "2011-01-02"),
                ("3", "11111", 1, 2, 1, "2011-02-01"),
                ("3", "22222", 1, 2, 1, "2011-02-01"),
                ("4", "11111", 1, 2, None, "2011-01-01"),
            ],
            columns=[
                "Invoice",
                "StockCode",
                "Quantity",
                "Price",
                "Customer ID",
                "InvoiceDate",
            ],
        )
        self.p = pd.DataFrame(
            [
                dict(
                    bundle="pair",
                    a="11111",
                    b="22222",
                    support=0.1,
                    confidence=0.4,
                    lift=2,
                )
            ]
        )

    def features(self):
        return snapshot(clean(self.d), self.p, pd.Timestamp("2011-02-01"), True)

    def test_clean(self):
        invalid = [
            self.d.assign(**{k: v})
            for k, v in [
                ("Invoice", "C1"),
                ("Quantity", 0),
                ("Price", -1),
                ("StockCode", "POST"),
            ]
        ]
        self.assertEqual(len(clean(pd.concat([self.d, self.d, *invalid]))), 5)
        with self.assertRaises(ValueError):
            clean(pd.DataFrame())

    def test_cutoff(self):
        f = self.features()
        self.assertEqual(len(f), 1)
        self.assertEqual(
            list(f.loc[0, ["orders", "days", "spend", "together", "target"]]),
            [2, 30, 4, 0, 1],
        )
        self.d.loc[3, "Invoice"] = "5"
        self.assertEqual(self.features().target.iloc[0], 0)
        self.d.loc[2:3, "InvoiceDate"] = "2011-04-02"
        self.d.loc[3, "Invoice"] = "3"
        self.assertEqual(self.features().target.iloc[0], 0)

    def test_score(self):
        model = joblib.load("models/pairs.joblib")
        self.assertTrue(score(model, self.features()).probability.between(0, 1).all())

    @patch("src.db.store.MongoClient")
    def test_database(self, client):
        db = connect()
        client.return_value.admin.command.assert_called_once_with("ping")
        save(db.customers, [{"_id": k} for k in range(2001)])
        self.assertEqual(db.customers.bulk_write.call_count, 2)
        client.return_value.admin.command.side_effect = ConnectionError
        with self.assertRaises(ConnectionError):
            connect()

    def test_assistant(self):
        db = MagicMock()
        db.runs.find_one.return_value = {
            "sales": [{"Revenue": 14, "InvoiceDate": "May"}]
        }
        self.assertIn("May", answer("peak sales", db))

    def test_unavailable_database(self):
        from streamlit.testing.v1 import AppTest
        from pymongo.errors import ServerSelectionTimeoutError

        with patch(
            "src.utils.ui.database", side_effect=ServerSelectionTimeoutError("offline")
        ):
            app = AppTest.from_file("../app/main.py").run(timeout=30)
            self.assertFalse(app.exception)
            self.assertIn("MongoDB unavailable", app.error[0].value)

    def test_campaign_feedback(self):
        from streamlit.testing.v1 import AppTest

        pair = self.p.iloc[0].to_dict() | dict(name="Example", price=2)
        db = MagicMock()
        db.predictions.find.return_value.sort.return_value.limit.return_value = [
            dict(CustomerID=1, probability=0.1)
        ]
        with (
            patch("src.utils.ui.database", return_value=db),
            patch("src.utils.ui.catalogue", return_value=[pair]),
        ):
            app = AppTest.from_file("../app/pages/explore.py").run(timeout=30)
            for decision in ["Accept", "Reject"]:
                app.button(key=decision).click().run(timeout=30)
                self.assertFalse(app.exception)
                self.assertEqual(
                    db.feedback.insert_one.call_args.args[0]["decision"], decision
                )
            self.assertEqual(db.feedback.insert_one.call_count, 2)
