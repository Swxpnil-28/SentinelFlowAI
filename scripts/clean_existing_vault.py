"""
One-time cleanup for vaults that were populated before clean_content() /
the chunk-level boilerplate filter existed (see src/ingestion/content_processor.py).
The fix prevents *future* scrapes from storing nav/calendar/footer junk,
but doesn't retroactively touch chunks already persisted to disk -- this
script does that.

Run: python3 scripts/clean_existing_vault.py [--dry-run]
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import chromadb
from src.ingestion.content_processor import is_boilerplate_chunk


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Report what would be deleted without deleting.")
    parser.add_argument("--vault-path", default="./data/rbi_vault")
    parser.add_argument("--collection", default="regulatory_updates")
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=args.vault_path)
    collection = client.get_collection(name=args.collection)

    data = collection.get(include=["documents"])
    ids, documents = data["ids"], data["documents"]

    boilerplate_ids = [
        doc_id for doc_id, text in zip(ids, documents) if is_boilerplate_chunk(text)
    ]

    print(f"Total chunks in vault: {len(ids)}")
    print(f"Boilerplate chunks identified: {len(boilerplate_ids)} ({len(boilerplate_ids)/len(ids):.1%})")

    if not boilerplate_ids:
        print("Nothing to clean.")
        return

    if args.dry_run:
        print("Dry run -- not deleting. IDs that would be removed:")
        for bid in boilerplate_ids:
            print(f"  {bid}")
        return

    collection.delete(ids=boilerplate_ids)
    remaining = collection.count()
    print(f"Deleted {len(boilerplate_ids)} chunks. Vault now has {remaining} chunks.")


if __name__ == "__main__":
    main()
