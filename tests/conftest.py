"""tests/conftest.py — Shared fixtures for all Phase 1 tests."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def set_required_env(monkeypatch):
    """Ensure HF_TOKEN is always set so Settings can be loaded in tests."""
    monkeypatch.setenv("HF_TOKEN", "hf_test_token_fixture")
    monkeypatch.setenv("HF_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
    monkeypatch.setenv("LOG_LEVEL", "WARNING")


@pytest.fixture
def tmp_dir(tmp_path):
    """Return a temporary directory Path."""
    return tmp_path


@pytest.fixture
def sample_cv_text():
    return """
John Doe
Email: john.doe@example.com
Phone: +44 7700 900000
LinkedIn: linkedin.com/in/johndoe

PROFESSIONAL SUMMARY
Experienced software engineer with 8 years in Python and cloud infrastructure.

EXPERIENCE
Senior Software Engineer | Acme Corp | 2019 – 2024
- Led migration of monolithic application to microservices using Python and Kubernetes
- Reduced deployment time by 40% through CI/CD pipeline improvements using GitHub Actions
- Mentored a team of 5 junior engineers

Software Engineer | Beta Ltd | 2016 – 2019
- Built REST APIs using Django and PostgreSQL
- Implemented OAuth2 authentication flows

SKILLS
Python, Django, Flask, FastAPI, PostgreSQL, MySQL, MongoDB, Redis,
Docker, Kubernetes, AWS, Terraform, Git, CI/CD, REST APIs

EDUCATION
BSc Computer Science | University of London | 2016

CERTIFICATIONS
AWS Certified Solutions Architect – Associate (2022)

PROJECTS
Data Pipeline — Built an ETL pipeline processing 10M records daily using Apache Kafka and Python.
"""


@pytest.fixture
def sample_jd_text():
    return """
Senior Python Engineer — FinTech Scale-up
We are looking for a Senior Python Engineer with 5+ years of experience.

Requirements:
- Python (5+ years)
- Django or FastAPI
- PostgreSQL, Redis
- Docker, Kubernetes
- AWS or Azure
- REST API design
- CI/CD pipelines

Nice to have:
- Kafka or RabbitMQ
- Terraform
- GraphQL

Responsibilities:
- Design and implement scalable backend services
- Collaborate with cross-functional teams
- Mentor junior engineers
"""
