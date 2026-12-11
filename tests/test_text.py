import pytest

from ticketclf.text import clean_text, dedupe_key, scrub_pii, ticket_text


@pytest.mark.parametrize(
    ("raw", "token"),
    [
        ("contact jane.doe@example.co.uk today", "<EMAIL>"),
        ("call +44 20 7946 0958 now", "<PHONE>"),
        ("see https://intranet.example.com/x?y=1", "<URL>"),
        ("host 10.12.0.254 is down", "<IP>"),
        ("card 4111 1111 1111 1111 was charged", "<CARD>"),
        ("NI number AB 12 34 56 C", "<NI_NUMBER>"),
        ("my number is <tel_num>", "<PHONE>"),
        ("account <acc_num> locked", "<ACCOUNT>"),
        ("Regards, [Your Name]", "<NAME>"),
    ],
)
def test_scrub_pii(raw, token):
    out = scrub_pii(raw)
    assert token in out


def test_scrub_keeps_ordinary_numbers_and_words():
    assert scrub_pii("Node.js version 14.17 on 3 servers") == "Node.js version 14.17 on 3 servers"


def test_clean_text_handles_html_breaks_and_missing():
    assert clean_text("line one<br>line  two<br />") == "line one line two"
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_ticket_text_joins_subject_and_body():
    assert ticket_text("VPN down", "Cannot connect") == "VPN down. Cannot connect"
    assert ticket_text(None, "Cannot connect") == "Cannot connect"


def test_dedupe_key_ignores_case_and_punctuation():
    assert dedupe_key("Printer, NOT working!") == dedupe_key("printer not working")
