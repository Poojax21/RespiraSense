-- ============================================================
-- database/schema.sql — PostgreSQL Database Schema
-- ============================================================
-- Run this file in PostgreSQL to create all tables.
--
-- HOW TO RUN:
--   1. Open pgAdmin or psql terminal
--   2. Connect to your database
--   3. Run: \i path/to/schema.sql
--   OR paste this into pgAdmin's Query Tool and press F5
-- ============================================================


-- Create the database (run this separately if needed)
-- CREATE DATABASE respirasense;


-- ============================================================
-- TABLE: users
-- Stores registered user accounts
-- ============================================================
CREATE TABLE IF NOT EXISTS users (
    user_id     SERIAL PRIMARY KEY,          -- Auto-incrementing unique ID
    name        VARCHAR(100) NOT NULL,        -- Full name
    email       VARCHAR(150) UNIQUE NOT NULL, -- Must be unique
    password    VARCHAR(255) NOT NULL,        -- Stored as hashed value (never plain text)
    role        VARCHAR(20) DEFAULT 'user',   -- 'user', 'admin', 'doctor'
    created_at  TIMESTAMP DEFAULT NOW()       -- When account was created
);


-- ============================================================
-- TABLE: symptoms
-- Master list of all possible symptoms in the system
-- ============================================================
CREATE TABLE IF NOT EXISTS symptoms (
    symptom_id      SERIAL PRIMARY KEY,
    symptom_name    VARCHAR(100) UNIQUE NOT NULL,  -- e.g. "Fever", "Cough"
    description     TEXT,                           -- Plain English description
    severity_weight FLOAT DEFAULT 1.0               -- How serious this symptom is (1.0 = normal)
);


-- ============================================================
-- TABLE: diseases
-- Master list of all respiratory diseases the system knows
-- ============================================================
CREATE TABLE IF NOT EXISTS diseases (
    disease_id   SERIAL PRIMARY KEY,
    disease_name VARCHAR(100) UNIQUE NOT NULL,  -- e.g. "Pneumonia", "Asthma"
    icd_code     VARCHAR(20),                   -- International Classification of Diseases code
    description  TEXT,                          -- Medical description
    prior_prob   FLOAT DEFAULT 0.10             -- Prior probability P(Disease) for Bayesian model
);


-- ============================================================
-- TABLE: patients
-- Patient profile information (optional, for logged-in users)
-- ============================================================
CREATE TABLE IF NOT EXISTS patients (
    patient_id  SERIAL PRIMARY KEY,
    user_id     INT REFERENCES users(user_id) ON DELETE CASCADE,
    age         INT,
    gender      VARCHAR(10),                    -- 'Male', 'Female', 'Other'
    created_at  TIMESTAMP DEFAULT NOW()
);


-- ============================================================
-- TABLE: predictions
-- Stores the history of every diagnosis made by the system
-- ============================================================
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id   SERIAL PRIMARY KEY,
    user_id         INT REFERENCES users(user_id) ON DELETE SET NULL,
    symptoms_used   TEXT NOT NULL,              -- JSON array of symptom names
    top_disease     VARCHAR(100) NOT NULL,      -- The #1 predicted disease
    probability     FLOAT NOT NULL,             -- Confidence of top prediction (0.0–1.0)
    all_results     TEXT,                       -- JSON of all disease probabilities
    explanation     TEXT,                       -- JSON of XAI explanation data
    created_at      TIMESTAMP DEFAULT NOW()
);


-- ============================================================
-- SEED DATA — Insert initial symptoms
-- ============================================================
INSERT INTO symptoms (symptom_name, description, severity_weight) VALUES
    ('Fever',              'Elevated body temperature above 38°C',          1.5),
    ('Cough',              'Forceful expulsion of air from the lungs',       1.0),
    ('Shortness of Breath','Difficulty breathing or feeling breathless',     2.0),
    ('Chest Pain',         'Discomfort or pain in the chest area',           2.0),
    ('Wheezing',           'High-pitched whistling sound when breathing',    1.5),
    ('Fatigue',            'Extreme tiredness or lack of energy',            1.0),
    ('Sore Throat',        'Pain or irritation in the throat',               1.0),
    ('Runny Nose',         'Excess mucus drainage from the nasal passages',  0.8),
    ('Loss of Smell',      'Inability to detect odors (anosmia)',            1.3),
    ('Persistent Cough',   'Cough lasting more than 3 weeks',               1.8)
ON CONFLICT (symptom_name) DO NOTHING;


-- ============================================================
-- SEED DATA — Insert diseases with prior probabilities
-- ============================================================
INSERT INTO diseases (disease_name, icd_code, prior_prob) VALUES
    ('Pneumonia',   'J18', 0.08),
    ('Influenza',   'J11', 0.18),
    ('Asthma',      'J45', 0.12),
    ('COVID-19',    'U07', 0.10),
    ('Bronchitis',  'J40', 0.20),
    ('Tuberculosis','A15', 0.04),
    ('Common Cold', 'J00', 0.28)
ON CONFLICT (disease_name) DO NOTHING;


-- Confirm creation
SELECT 'Database schema created successfully!' AS status;
SELECT COUNT(*) AS symptom_count FROM symptoms;
SELECT COUNT(*) AS disease_count FROM diseases;
