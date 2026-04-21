# ============================================================
# database/connection.py — PostgreSQL Database Connection
# ============================================================
# This file sets up the connection between our Python backend
# and the PostgreSQL database.
#
# SQLAlchemy is the library that lets Python talk to databases
# without writing raw SQL for everything.
# ============================================================

import os
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Read the database URL from our .env file
# Example: postgresql://postgres:password@localhost:5432/respirasense
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:password@localhost:5432/respirasense"
)

# Create the database engine
# The engine is the core interface to the database
engine = create_engine(
    DATABASE_URL,
    echo=True  # Set to False in production (stops printing all SQL queries)
)

# SessionLocal is a factory that creates database sessions
# Each session is one "conversation" with the database
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base class for all our database models (tables)
# Every table class will inherit from this Base
Base = declarative_base()


# ============================================================
# Dependency function — used by FastAPI endpoints
# ============================================================
# FastAPI will call this function for every request that needs
# the database. It creates a session, gives it to the endpoint,
# then closes it when done.

def get_db():
    """
    Generator function that creates and manages a database session.
    Usage in FastAPI: db: Session = Depends(get_db)
    """
    db = SessionLocal()
    try:
        yield db          # Give the session to the endpoint
    finally:
        db.close()        # Always close after request is done


def create_tables():
    """
    Creates all database tables defined in our models.
    Call this once when setting up the database for the first time.
    """
    from backend.models import user, disease, prediction  # Import models so Base knows about them
    Base.metadata.create_all(bind=engine)
    print("✓ All database tables created successfully")
