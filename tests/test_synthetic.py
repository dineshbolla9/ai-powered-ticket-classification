"""The synthetic fixture generator (issue #2)."""

import pandas as pd

from tests.conftest import FIXTURE
from ticketclf.synthetic import COLUMNS, QUEUES, generate


def test_generator_is_deterministic_and_matches_committed_fixture():
    assert generate().equals(generate())
    committed = pd.read_csv(FIXTURE)
    fresh = generate()
    assert list(committed.columns) == COLUMNS
    pd.testing.assert_frame_equal(committed[["subject", "body", "queue", "priority"]], fresh[["subject", "body", "queue", "priority"]])


def test_generator_shape():
    df = generate(per_queue=12, n_german=4, seed=1)
    assert len(df) == 12 * len(QUEUES) + 4
    assert (df[df.language == "en"].queue.value_counts() == 12).all()
    assert set(df.priority) == {"high", "medium", "low"}
    assert not df.duplicated(["subject", "body"]).any()


def test_prepare_on_fixture_has_no_leakage(sample_data):
    audit = sample_data.report["leakage_audit_test_vs_train"]
    assert audit["share_test_with_train_neighbour_ge_0_7"] == 0.0
    assert sample_data.report["largest_near_duplicate_group"] < 20
