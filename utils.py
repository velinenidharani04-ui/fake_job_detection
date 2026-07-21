"""
utils.py
--------
Helper functions used by the Streamlit app:
- Rule-based "red flag" / "green flag" detection for explainability
- Extraction of the most influential words the ML model used for its decision
"""

import re
import numpy as np

# Phrases commonly associated with fraudulent job postings
RED_FLAGS = [
    ("processing fee", "Asks the applicant to pay a processing/registration fee"),
    ("training fee", "Asks the applicant to pay an upfront training fee"),
    ("refundable deposit", "Requests a 'refundable' deposit before starting"),
    ("wire transfer", "Requests payment via wire transfer"),
    ("gift card", "Requests payment via gift cards (a classic scam pattern)"),
    ("cryptocurrency", "Requests payment or payout in cryptocurrency"),
    ("bank account", "Asks for bank account details very early in the process"),
    ("routing number", "Asks for bank routing number before any formal hiring step"),
    ("social security", "Requests a Social Security number before formal hiring"),
    ("no experience required", "Claims no experience is required for a well-paid role"),
    ("no interview", "States no interview is necessary"),
    ("guaranteed job", "Promises a 'guaranteed' job with no selection process"),
    ("pre-selected", "Claims you were 'pre-selected' without applying"),
    ("reship", "Involves reshipping/forwarding packages (common scam pattern)"),
    ("whatsapp", "Asks you to move the conversation to WhatsApp/Telegram"),
    ("gmail.com", "Recruiter uses a personal/free email domain instead of a company domain"),
    ("yahoo.com", "Recruiter uses a personal/free email domain instead of a company domain"),
    ("act now", "Uses high-pressure urgency language"),
    ("limited seats", "Uses high-pressure scarcity/urgency language"),
    ("hurry", "Uses high-pressure urgency language"),
    ("earn $", "Advertises a specific, often unrealistic, guaranteed earnings figure"),
    ("$$$", "Uses excessive dollar-sign / all-caps hype language typical of scams"),
]

# Phrases commonly associated with legitimate job postings
GREEN_FLAGS = [
    ("careers portal", "Directs applicants to an official careers portal"),
    ("cover letter", "Requests a standard resume/cover letter application"),
    ("health insurance", "Mentions standard employee benefits (health insurance)"),
    ("401(k)", "Mentions standard retirement benefits (401k)"),
    ("linkedin", "References official channels such as LinkedIn"),
    ("interview", "Describes a normal interview process"),
    ("bachelor's degree", "Lists concrete educational/experience requirements"),
    ("years of experience", "Lists concrete experience requirements"),
    ("salary range", "Provides a transparent salary range"),
    ("no application fee", "Explicitly states there is no application fee"),
    ("never ask applicants to pay", "Explicitly states the company never charges applicants"),
]


def find_flags(text: str, flag_list):
    text_lower = text.lower()
    found = []
    for phrase, reason in flag_list:
        if phrase in text_lower:
            found.append(reason)
    return found


def get_rule_based_flags(text: str):
    """Returns (red_flag_reasons, green_flag_reasons)."""
    red = find_flags(text, RED_FLAGS)
    green = find_flags(text, GREEN_FLAGS)
    return red, green


def get_top_model_words(text: str, vectorizer, model, top_n: int = 6):
    """
    Returns the top words present in the input text that pushed the model's
    decision towards FAKE and towards REAL, based on logistic regression
    coefficients (positive coef -> fake class, since label 1 = fake).
    """
    vec = vectorizer.transform([text])
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]

    nonzero_idx = vec.nonzero()[1]
    if len(nonzero_idx) == 0:
        return [], []

    contributions = vec.toarray()[0][nonzero_idx] * coefs[nonzero_idx]
    words = feature_names[nonzero_idx]

    order = np.argsort(contributions)
    fake_words = [w for w in words[order[::-1]][:top_n] if w.isalpha()]
    real_words = [w for w in words[order][:top_n] if w.isalpha()]

    return fake_words, real_words


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text