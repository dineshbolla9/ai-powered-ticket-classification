"""Synthetic support tickets for tests and demos, released under this repository's MIT licence.

Replaces the CC BY-NC sample that the test-suite used to ship (issue #2). Every ticket is assembled
from independent pools of phrases, so the output has the same columns as the public
``customer-support-tickets`` dataset but contains no text from it.

Design notes
- Each queue has its own subject and body phrases; the body also draws generic openers,
  context sentences and sign-offs shared by every queue, so the classifier has to find the
  queue-specific words rather than memorise whole templates.
- Priority is signalled by urgency phrases. A fraction of labels is deliberately noisy
  (``label_noise``) because real priorities are subjective; models should not reach 100 %.
- Tickets are combined from many slots so that near-duplicate grouping in
  :mod:`ticketclf.data` (TF-IDF cosine >= 0.6) does not merge large families.
- Output is fully determined by ``seed``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "subject",
    "body",
    "answer",
    "type",
    "queue",
    "priority",
    "language",
    "version",
    *[f"tag_{i}" for i in range(1, 9)],
]

PRODUCTS = [
    "the analytics dashboard",
    "our CRM workspace",
    "the mobile app",
    "the reporting module",
    "the desktop client",
    "the customer portal",
    "the inventory tool",
    "the scheduling service",
    "the payroll add-on",
    "the data export feature",
    "the team calendar",
    "the document editor",
    "the API gateway",
    "the chat widget",
    "the backup agent",
]
DEVICES = ["laptop", "workstation", "tablet", "phone", "thin client", "MacBook", "Windows PC", "Linux desktop"]
TEAMS = ["finance", "marketing", "the warehouse", "our sales team", "the legal department", "operations", "the design team", "customer success"]
TIMES = [
    "since Monday",
    "after yesterday's update",
    "for two days",
    "since this morning",
    "intermittently this week",
    "since the last release",
    "since we migrated",
    "after the weekend",
]

QUEUES: dict[str, dict[str, list[str]]] = {
    "Technical Support": {
        "subject": [
            "Error when opening {product}",
            "{product_c} crashes on start",
            "Integration with {product} fails",
            "Sync error in {product}",
            "{product_c} returns an error code",
        ],
        "body": [
            "{product_c} shows error code {code} {time}.",
            "The integration between {product} and our ERP stopped syncing records.",
            "Clearing the cache and reinstalling did not fix the crash.",
            "The stack trace mentions a null reference in the plugin loader.",
            "API calls to {product} time out after thirty seconds.",
            "Logs show repeated authentication token refresh failures.",
            "The configuration file seems to be ignored after the upgrade.",
            "Webhook deliveries from {product} are failing with HTTP 500.",
        ],
        "tags": ["Technical", "Bug", "Integration", "Error"],
    },
    "Product Support": {
        "subject": [
            "How do I use a feature in {product}",
            "Question about {product} settings",
            "Cannot find option in {product}",
            "Help configuring {product}",
        ],
        "body": [
            "I cannot find where to change the default view in {product}.",
            "Is there a way to export filtered results from {product} to Excel?",
            "The user guide does not explain how templates work in {product}.",
            "We would like to know whether {product} supports bulk editing.",
            "Which settings control the notification frequency in {product}?",
            "The tutorial video for {product} seems out of date.",
            "Can custom fields be added to the forms in {product}?",
            "How do we share a saved report with colleagues in {product}?",
        ],
        "tags": ["Product", "Feature", "Documentation", "Guidance"],
    },
    "IT Support": {
        "subject": [
            "VPN not connecting on my {device}",
            "New {device} setup needed",
            "Printer offline in the office",
            "Password reset for {team}",
            "Wi-Fi drops on {device}",
        ],
        "body": [
            "My {device} cannot connect to the company VPN {time}.",
            "The office printer on the second floor shows offline for {team}.",
            "I need a new {device} configured with the standard software image.",
            "My Active Directory account is locked after the password change.",
            "Outlook keeps asking for credentials on my {device}.",
            "The shared network drive is not mapping at login.",
            "Multi-factor authentication codes are not arriving on my phone.",
            "The {device} needs the latest security patches installed.",
        ],
        "tags": ["IT", "Network", "Hardware", "Access"],
    },
    "Billing and Payments": {
        "subject": [
            "Charged twice for subscription",
            "Invoice {invoice} is incorrect",
            "Refund request",
            "Update payment method",
            "Question about billing cycle",
        ],
        "body": [
            "We were charged twice for the {month} subscription.",
            "Invoice {invoice} lists more seats than we have.",
            "Please refund the duplicate payment to our corporate card.",
            "The VAT number is missing from our latest invoice.",
            "We want to switch from monthly to annual billing.",
            "Our card was declined although the account has funds.",
            "Could you send a copy of every invoice for the last quarter?",
            "The discount agreed in our contract was not applied.",
        ],
        "tags": ["Billing", "Payment", "Invoice", "Refund"],
    },
    "Returns and Exchanges": {
        "subject": ["Return a damaged item", "Exchange order {order}", "Wrong size delivered", "Return label request"],
        "body": [
            "Order {order} arrived with a cracked casing.",
            "We received the wrong model and would like to exchange it.",
            "Please send a prepaid return label for order {order}.",
            "The replacement unit has the same defect as the original.",
            "How long does a refund take after the courier collects the parcel?",
            "Two items in the shipment were missing their accessories.",
            "We would like to swap the item for the larger version.",
            "The packaging was damaged in transit and the screen is scratched.",
        ],
        "tags": ["Returns", "Exchange", "Shipping", "Order"],
    },
    "Sales and Pre-Sales": {
        "subject": ["Pricing for {seats} seats", "Request a product demo", "Enterprise plan question", "Quote for {team}"],
        "body": [
            "We are evaluating {product} for about {seats} users and need a quote.",
            "Could your sales team arrange a demo next week?",
            "Does the enterprise plan include single sign-on and audit logs?",
            "We would like volume pricing for a three-year commitment.",
            "Is a free trial available before we purchase licences?",
            "Please compare the professional and enterprise tiers for us.",
            "Our procurement team needs a formal proposal and terms.",
            "Can you confirm whether on-premise deployment is offered?",
        ],
        "tags": ["Sales", "Pricing", "Demo", "Lead"],
    },
    "Customer Service": {
        "subject": ["Complaint about response time", "Update my account details", "Feedback on recent experience", "Cancel my account"],
        "body": [
            "I have waited a week without a reply to my previous message.",
            "Please update the contact email on our account.",
            "The agent I spoke to was very helpful and I wanted to say thanks.",
            "We would like to close our account at the end of the term.",
            "Our company address has changed and the records need updating.",
            "I am not satisfied with how my earlier complaint was handled.",
            "Please transfer account ownership to a colleague.",
            "Could you confirm that my newsletter preferences were saved?",
        ],
        "tags": ["Customer", "Account", "Feedback", "Complaint"],
    },
    "Human Resources": {
        "subject": ["Question about leave policy", "Payslip discrepancy", "Onboarding a new hire", "Benefits enrolment"],
        "body": [
            "How many days of annual leave can be carried over to next year?",
            "My payslip for {month} shows the wrong overtime hours.",
            "A new hire in {team} starts next Monday and needs onboarding.",
            "I would like to enrol my partner in the health insurance plan.",
            "Where can I find the parental leave policy?",
            "Please update my bank details for salary payments.",
            "The training budget request form is not available on the intranet.",
            "I need an employment confirmation letter for a rental application.",
        ],
        "tags": ["HR", "Policy", "Payroll", "Onboarding"],
    },
    "Service Outages and Maintenance": {
        "subject": ["{product_c} is down", "Outage affecting {team}", "Scheduled maintenance question", "Service unavailable"],
        "body": [
            "{product_c} is completely unavailable for everyone in {team}.",
            "The status page shows all green but the service is down.",
            "Is there scheduled maintenance tonight that would explain the outage?",
            "Pages load extremely slowly across all regions {time}.",
            "The database cluster seems unreachable from our network.",
            "We need an incident report for yesterday's downtime.",
            "Users receive a gateway timeout when they log in.",
            "Please share the maintenance window for the next upgrade.",
        ],
        "tags": ["Outage", "Maintenance", "Incident", "Availability"],
    },
    "General Inquiry": {
        "subject": ["General question", "Information request", "Where can I find this", "Partnership enquiry"],
        "body": [
            "Could you tell me where your offices are located?",
            "Do you publish a roadmap for upcoming releases?",
            "We are interested in a partnership and would like a contact.",
            "Is there a community forum where users share tips?",
            "What are your support hours during public holidays?",
            "Do you offer discounts for non-profit organisations?",
            "Where can I read your data protection policy?",
            "Who should we contact about press enquiries?",
        ],
        "tags": ["General", "Information", "Inquiry", "Contact"],
    },
}

OPENERS = [
    "Hello,",
    "Hi team,",
    "Dear support,",
    "Good morning,",
    "Hello there,",
    "Hi,",
    "Dear team,",
    "Greetings,",
]
CONTEXT = [
    "This affects {team}.",
    "We noticed it {time}.",
    "I am writing on behalf of {team}.",
    "Several colleagues have reported the same thing.",
    "Our account number is {account}.",
    "I have attached screenshots for reference.",
    "This is the first time we have contacted you about it.",
    "We are on the business plan.",
    "Nothing changed on our side recently.",
]
URGENCY = {
    "high": [
        "This is urgent and blocks our work.",
        "Please treat this as a priority today.",
        "Production is affected and we are losing revenue.",
        "We need an answer within the hour.",
        "This is critical for a client deadline tomorrow.",
    ],
    "medium": [
        "Please look into this when you can this week.",
        "A reply in the next few days would help.",
        "It is causing some inconvenience.",
        "We have a workaround for now.",
        "",
    ],
    "low": [
        "There is no rush.",
        "Whenever convenient is fine.",
        "This is just for our information.",
        "Low priority, but we wanted to mention it.",
        "No urgency at all.",
    ],
}
SIGNOFFS = ["Thanks,", "Kind regards,", "Best regards,", "Many thanks,", "Thank you in advance,", "Cheers,"]
TYPE_BY_QUEUE = {
    "Technical Support": ["Incident", "Problem"],
    "IT Support": ["Incident", "Request"],
    "Product Support": ["Request", "Problem"],
    "Billing and Payments": ["Request", "Problem"],
    "Returns and Exchanges": ["Request", "Change"],
    "Sales and Pre-Sales": ["Request"],
    "Customer Service": ["Request", "Change"],
    "Human Resources": ["Request", "Change"],
    "Service Outages and Maintenance": ["Incident", "Problem"],
    "General Inquiry": ["Request"],
}
ANSWERS = [
    "Thank you for contacting us. We are looking into this and will update you shortly.",
    "Thanks for the details. Could you confirm the account and the time this started?",
    "We have passed this to the responsible team and will follow up within one business day.",
    "Thank you for your message. Please reply with any error messages or screenshots you have.",
]
GERMAN = [
    ("Problem mit der Anmeldung", "Ich kann mich seit heute nicht mehr anmelden. Bitte um Hilfe."),
    ("Rechnung fehlerhaft", "Auf der letzten Rechnung stimmt die Anzahl der Lizenzen nicht."),
    ("Drucker offline", "Der Drucker im Büro ist seit gestern nicht erreichbar."),
    ("Rücksendung", "Die Lieferung war beschädigt, bitte senden Sie ein Rücksendeetikett."),
]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def _fill(text: str, rng: np.random.Generator) -> str:
    product = str(rng.choice(PRODUCTS))
    values = {
        "product": product,
        "product_c": product[0].upper() + product[1:],
        "device": str(rng.choice(DEVICES)),
        "team": str(rng.choice(TEAMS)),
        "time": str(rng.choice(TIMES)),
        "code": f"E{int(rng.integers(100, 999))}",
        "invoice": f"INV-{int(rng.integers(10000, 99999))}",
        "order": f"#{int(rng.integers(100000, 999999))}",
        "seats": str(int(rng.choice([25, 50, 120, 300, 750]))),
        "month": str(rng.choice(MONTHS)),
        "account": f"AC{int(rng.integers(1000, 9999))}",
    }
    return text.format(**values)


def _ticket(queue: str, rng: np.random.Generator, label_noise: float) -> dict:
    spec = QUEUES[queue]
    priority = str(rng.choice(["high", "medium", "low"], p=[0.32, 0.40, 0.28]))
    cue = str(rng.choice(URGENCY[priority]))
    if rng.random() < label_noise:  # subjective priorities: the label disagrees with the wording
        priority = str(rng.choice([p for p in URGENCY if p != priority]))
    k = int(rng.integers(2, 4))
    sentences = [_fill(s, rng) for s in rng.choice(spec["body"], size=k, replace=False)]
    sentences.insert(int(rng.integers(0, k + 1)), _fill(str(rng.choice(CONTEXT)), rng))
    body = " ".join([str(rng.choice(OPENERS)), *sentences, cue, str(rng.choice(SIGNOFFS))]).replace("  ", " ")
    tags = [str(t) for t in rng.choice(spec["tags"], size=int(rng.integers(2, 5)), replace=False)]
    return {
        "subject": _fill(str(rng.choice(spec["subject"])), rng),
        "body": body,
        "answer": str(rng.choice(ANSWERS)),
        "type": str(rng.choice(TYPE_BY_QUEUE[queue])),
        "queue": queue,
        "priority": priority,
        "language": "en",
        "version": 1,
        **{f"tag_{i + 1}": (tags[i] if i < len(tags) else None) for i in range(8)},
    }


def generate(per_queue: int = 90, n_german: int = 20, seed: int = 7, label_noise: float = 0.1) -> pd.DataFrame:
    """Return a shuffled DataFrame of synthetic tickets with the public dataset's columns."""
    rng = np.random.default_rng(seed)
    rows = [_ticket(q, rng, label_noise) for q in QUEUES for _ in range(per_queue)]
    for i in range(n_german):  # exercises the English-only filter in ticketclf.data.load_english
        subject, body = GERMAN[i % len(GERMAN)]
        row = _ticket(list(QUEUES)[i % len(QUEUES)], rng, label_noise)
        rows.append({**row, "subject": subject, "body": body, "language": "de"})
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def write(path: Path, **kwargs) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    generate(**kwargs).to_csv(path, index=False)
    return path
