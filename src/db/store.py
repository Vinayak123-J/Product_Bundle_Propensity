import os
from dotenv import load_dotenv
from pymongo import MongoClient, ReplaceOne
from itertools import islice


def connect():
    load_dotenv(".env")
    client = MongoClient(
        os.getenv("MONGO_URI", "mongodb://localhost:27017"),
        serverSelectionTimeoutMS=2200,
    )
    client.admin.command("ping")
    return client[os.getenv("MONGO_DB", "bundle_propensity")]


def save(collection, records):
    records = iter(records)
    while batch := list(islice(records, 2000)):
        collection.bulk_write(
            [ReplaceOne({"_id": r["_id"]}, r, upsert=True) for r in batch],
            ordered=False,
        )
