import pandas as pd

from tests.conftest import FIXTURE
from ticketclf.data import drop_duplicates, near_duplicate_groups, prepare


def test_only_english_and_no_leakage(sample_data):
    d = sample_data
    assert d.report["english_tickets"] == 900  # 20 German rows in the fixture are excluded
    groups = [set(x["group_id"]) for x in (d.train, d.val, d.test)]
    assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]
    texts = [set(x["text"].str.lower()) for x in (d.train, d.val, d.test)]
    assert not texts[0] & texts[2] and not texts[1] & texts[2]
    assert sum(d.report["split_sizes"].values()) == d.report["tickets_after_cleaning"]
    assert d.report["leakage_audit_test_vs_train"]["share_test_with_train_neighbour_ge_0_7"] == 0


def test_split_is_reproducible():
    a, b = prepare(FIXTURE), prepare(FIXTURE)
    assert a.test["ticket_id"].tolist() == b.test["ticket_id"].tolist()


def test_all_classes_present_in_each_split(sample_data):
    for part in (sample_data.train, sample_data.val, sample_data.test):
        assert part["queue"].nunique() == 10


def test_duplicates_with_conflicting_labels_are_dropped():
    df = pd.DataFrame(
        {
            "ticket_id": [1, 2, 3, 4],
            "text": ["Printer broken today", "printer broken today!", "VPN is down again", "VPN is down again"],
            "queue": ["IT Support", "Product Support", "IT Support", "IT Support"],
            "priority": ["low", "low", "high", "high"],
            "type": ["Incident"] * 4,
        }
    )
    out, stats = drop_duplicates(df)
    assert stats["dropped_conflicting_duplicates"] == 2
    assert stats["dropped_exact_duplicates"] == 1
    assert out["text"].tolist() == ["VPN is down again"]


def test_near_duplicates_share_a_group():
    texts = pd.Series(
        [
            "The VPN connection drops every few minutes for the whole finance team",
            "The VPN connection drops every few minutes for the entire finance team",
            "Invoice 3 was charged twice this month, please refund",
        ]
    )
    g = near_duplicate_groups(texts)
    assert g[0] == g[1] != g[2]
