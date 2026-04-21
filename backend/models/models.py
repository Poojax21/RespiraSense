# ============================================================
# backend/models/models.py — SQLAlchemy Database Models
# ============================================================
# These Python classes represent our database tables.
# SQLAlchemy will automatically map them to PostgreSQL tables.
#
# Think of each class = one table in the database.
# Each attribute = one column in that table.
# ============================================================

from sqlalchemy import Column, Integer, String, Float, Text, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from database.connection import Base


# ============================================================
# User Model — maps to the "users" table
# ============================================================
class User(Base):
    __tablename__ = "users"

    user_id    = Column(Integer, primary_key=True, index=True)
    name       = Column(String(100), nullable=False)
    email      = Column(String(150), unique=True, nullable=False, index=True)
    password   = Column(String(255), nullable=False)   # Always stored hashed!
    role       = Column(String(20), default="user")
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationship — one user can have many predictions
    predictions = relationship("Prediction", back_populates="user")

    def __repr__(self):
        return f"<User(id={self.user_id}, email={self.email})>"


# ============================================================
# Symptom Model — maps to the "symptoms" table
# ============================================================
class Symptom(Base):
    __tablename__ = "symptoms"

    symptom_id      = Column(Integer, primary_key=True, index=True)
    symptom_name    = Column(String(100), unique=True, nullable=False)
    description     = Column(Text)
    severity_weight = Column(Float, default=1.0)

    def __repr__(self):
        return f"<Symptom(name={self.symptom_name})>"


# ============================================================
# Disease Model — maps to the "diseases" table
# ============================================================
class Disease(Base):
    __tablename__ = "diseases"

    disease_id   = Column(Integer, primary_key=True, index=True)
    disease_name = Column(String(100), unique=True, nullable=False)
    icd_code     = Column(String(20))
    description  = Column(Text)
    prior_prob   = Column(Float, default=0.10)  # P(Disease) prior

    def __repr__(self):
        return f"<Disease(name={self.disease_name}, prior={self.prior_prob})>"


# ============================================================
# Patient Model — maps to the "patients" table
# ============================================================
class Patient(Base):
    __tablename__ = "patients"

    patient_id = Column(Integer, primary_key=True, index=True)
    user_id    = Column(Integer, ForeignKey("users.user_id"))
    age        = Column(Integer)
    gender     = Column(String(10))
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    def __repr__(self):
        return f"<Patient(id={self.patient_id}, age={self.age})>"


# ============================================================
# Prediction Model — maps to the "predictions" table
# ============================================================
class Prediction(Base):
    __tablename__ = "predictions"

    prediction_id = Column(Integer, primary_key=True, index=True)
    user_id       = Column(Integer, ForeignKey("users.user_id"), nullable=True)
    symptoms_used = Column(Text, nullable=False)    # Stored as JSON string
    top_disease   = Column(String(100), nullable=False)
    probability   = Column(Float, nullable=False)
    all_results   = Column(Text)                    # All disease probs as JSON
    explanation   = Column(Text)                    # XAI data as JSON
    created_at    = Column(DateTime(timezone=True), server_default=func.now())

    # Relationship — link back to the user
    user = relationship("User", back_populates="predictions")

    def __repr__(self):
        return f"<Prediction(disease={self.top_disease}, prob={self.probability:.2f})>"
