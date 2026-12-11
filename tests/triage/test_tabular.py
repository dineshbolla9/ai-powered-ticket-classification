from ticketclf.triage.tabular import suggest_mapping


def test_exact_names_are_suggested():
    cols = ["Ticket ID", "Subject", "Description", "Queue", "Priority"]
    expected = {"external_id": "Ticket ID", "subject": "Subject", "body": "Description", "queue": "Queue", "priority": "Priority"}
    assert suggest_mapping(cols) == expected


def test_whole_word_fallback():
    m = suggest_mapping(["Ticket Number", "Title", "Description", "Assigned Team", "Urgency"])
    assert m["queue"] == "Assigned Team"


def test_fallback_skips_ambiguous_and_generic_names():
    # two columns contain "team": no guess; "Customer ID" must not become the ticket ID
    m = suggest_mapping(["Customer ID", "Body", "Support Team", "Previous Team"])
    assert "queue" not in m
    assert "external_id" not in m
