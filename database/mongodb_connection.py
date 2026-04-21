"""
================================================================
database/mongodb_connection.py — MongoDB Connection
================================================================
This file sets up the MongoDB connection for RespiraSense AI.

MongoDB stores data as documents (like JSON) instead of tables.
This is perfect for our project because:
  - Predictions are naturally JSON-shaped
  - No rigid table schema needed
  - Easy to store nested data (symptoms, results, explanations)

HOW IT WORKS:
  MongoClient → connects to MongoDB server
  Database    → our "respirasense" database
  Collection  → like a table (users, predictions, etc.)

CONNECTION:
  Local MongoDB runs at: mongodb://localhost:27017
================================================================
"""

import os
from pymongo import MongoClient
from pymongo.database import Database
from dotenv import load_dotenv

load_dotenv()

# ================================================================
# CONNECTION SETTINGS
# ================================================================
MONGO_URL = os.getenv("MONGO_URL", "mongodb://localhost:27017")
DB_NAME   = os.getenv("DB_NAME",   "respirasense")

# ================================================================
# COLLECTION NAMES
# (like table names in SQL)
# ================================================================
COLLECTIONS = {
    "users":       "users",
    "symptoms":    "symptoms",
    "diseases":    "diseases",
    "predictions": "predictions",
    "cpt":         "cpt_values",
}

# ================================================================
# CREATE CLIENT (module-level singleton)
# ================================================================
# MongoClient is the connection to MongoDB.
# We create ONE instance and reuse it everywhere.
client = MongoClient(MONGO_URL)
db: Database = client[DB_NAME]


def get_database() -> Database:
    """
    Returns the MongoDB database instance.
    Use this in FastAPI routes as a dependency.

    Usage:
        from database.mongodb_connection import get_database
        db = get_database()
        db.predictions.insert_one({...})
    """
    return db


def get_collection(name: str):
    """Get a specific collection by name"""
    return db[COLLECTIONS.get(name, name)]


def test_connection() -> bool:
    """Test if MongoDB is reachable. Returns True if connected."""
    try:
        client.admin.command("ping")
        return True
    except Exception as e:
        print(f"❌ MongoDB connection failed: {e}")
        return False
