"""Streamlit interface for the ticket classifier (decision support)."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ticketclf.config import Settings
from ticketclf.service import MAX_BATCH_ROWS, Predictor

BLUE, ORANGE, GREY, GRID = "#257de0", "#f47230", "#6b7280", "#e5e7eb"
SETTINGS = Settings.from_env()

st.set_page_config(page_title="Ticket Classification", layout="wide")


@st.cache_resource
def get_predictor() -> Predictor:
    return Predictor.load(SETTINGS.models_dir)


try:
    predictor = get_predictor()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

meta = predictor.metadata
st.title("AI Ticket Classification")
st.caption(
    f"Suggests a queue and a priority for English support tickets · model {meta['version']} · "
    "decision support: flagged tickets must be reviewed by a person"
)

tab_single, tab_batch, tab_eval, tab_about = st.tabs(["Classify a ticket", "Batch CSV", "Model evaluation", "Responsible use"])

EXAMPLE = (
    "VPN keeps disconnecting",
    "Since this morning several colleagues cannot stay connected to the company VPN. The connection drops every few "
    "minutes and we cannot reach the file server. We restarted the router but the problem persists.",
)


def _bar(probs: dict[str, float], color: str, title: str) -> go.Figure:
    items = sorted(probs.items(), key=lambda kv: kv[1])
    fig = go.Figure(
        go.Bar(
            x=[v for _, v in items],
            y=[k for k, _ in items],
            orientation="h",
            marker_color=color,
            text=[f"{v:.0%}" for _, v in items],
            textposition="outside",
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        template="simple_white", height=60 + 28 * len(items), margin={"l": 10, "r": 40, "t": 30, "b": 10}, title={"text": title, "font": {"size": 14}}
    )
    fig.update_xaxes(range=[0, 1.1], tickformat=".0%", showgrid=True, gridcolor=GRID)
    return fig


with tab_single:
    left, right = st.columns([1, 1], gap="large")
    with left:
        subject = st.text_input("Subject", value=EXAMPLE[0])
        body = st.text_area("Description", value=EXAMPLE[1], height=180)
        go_btn = st.button("Classify", type="primary")
    if go_btn or body:
        if len(body.strip()) < 3:
            left.warning("Enter a ticket description.")
        else:
            r = predictor.predict_one(body, subject)
            probs = predictor.class_probabilities(body, subject)
            with right:
                a, b = st.columns(2)
                a.metric("Suggested queue", r["predicted_queue"], f"{r['queue_confidence']:.0%} confidence", delta_color="off")
                b.metric("Suggested priority", r["predicted_priority"].title(), f"{r['priority_confidence']:.0%} confidence", delta_color="off")
                if r["needs_review"]:
                    st.warning("**Human review required**\n\n" + "\n".join(f"- {x}" for x in r["review_reasons"]))
                else:
                    st.success(r["recommendation"])
                st.markdown("**Words that pushed the suggestion**")
                ev = pd.DataFrame(r["queue_evidence"]).assign(model="queue")
                ev2 = pd.DataFrame(r["priority_evidence"]).assign(model="priority")
                evidence = pd.concat([ev, ev2], ignore_index=True)
                if len(evidence):
                    st.dataframe(evidence[["model", "term", "contribution"]], hide_index=True, use_container_width=True, height=220)
            c1, c2 = st.columns(2)
            c1.plotly_chart(_bar(probs["queue"], BLUE, "Queue probabilities"), use_container_width=True)
            c2.plotly_chart(_bar(probs["priority"], ORANGE, "Priority probabilities"), use_container_width=True)

with tab_batch:
    st.markdown(f"Upload a CSV with a `body` column (or `text` / `description`) and an optional `subject` column. Up to {MAX_BATCH_ROWS:,} rows.")
    up = st.file_uploader("Tickets CSV", type=["csv"])
    if up is not None:
        try:
            df = pd.read_csv(up, dtype=str)
            out = predictor.predict_frame(df)
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            st.error(f"Could not classify this file: {exc}")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Tickets", f"{len(out):,}")
            m2.metric("Need review", f"{out['needs_review'].mean():.0%}")
            m3.metric("Median queue confidence", f"{out['queue_confidence'].median():.0%}")
            st.dataframe(out, hide_index=True, use_container_width=True, height=420)
            st.download_button("Download results (CSV)", out.to_csv(index=False).encode("utf-8"), "classified_tickets.csv", "text/csv")

with tab_eval:
    reports = SETTINGS.reports_dir
    summary = meta["summary"]
    st.markdown(
        f"Trained on {meta['split_sizes']['train']:,} tickets; model and thresholds chosen on {meta['split_sizes']['val']:,} validation "
        f"tickets; figures below are from {meta['split_sizes']['test']:,} held-out test tickets that were not used for any choice."
    )
    cols = st.columns(4)
    for i, target in enumerate(("queue", "priority")):
        s = summary[target]
        cols[2 * i].metric(f"{target.title()} macro F1", f"{s['test']['f1_macro']:.3f}", f"model: {s['model']}", delta_color="off")
        auto = s["test_auto_accuracy"]
        cols[2 * i + 1].metric(
            f"{target.title()} auto-accepted",
            f"{s['test_auto_coverage']:.0%} of tickets",
            f"{auto:.0%} accurate" if auto is not None else "none",
            delta_color="off",
        )
    comp_path = reports / "model_comparison.csv"
    if comp_path.exists():
        comp = pd.read_csv(comp_path)
        st.subheader("Model comparison (test set)")
        show = comp[
            [
                "target",
                "model",
                "selected",
                "val_f1_macro",
                "test_accuracy",
                "test_precision_macro",
                "test_recall_macro",
                "test_f1_macro",
                "test_f1_weighted",
                "single_ms_p50",
            ]
        ]
        st.dataframe(show, hide_index=True, use_container_width=True)
        target = st.radio("Details for", ["queue", "priority"], horizontal=True)
        c1, c2 = st.columns([1.2, 1])
        fig_path = reports / "figures" / f"confusion_{target}.png"
        if fig_path.exists():
            c1.image(str(fig_path), caption="Confusion matrix (test set), rows normalised")
        pc = reports / f"per_class_{target}.csv"
        if pc.exists():
            c2.markdown("**Per-class performance (test)**")
            c2.dataframe(pd.read_csv(pc), hide_index=True, use_container_width=True)
        cov = reports / "figures" / "coverage_vs_accuracy.png"
        if cov.exists():
            c2.image(str(cov), caption="How the review threshold trades coverage for accuracy")
        terms = reports / f"top_terms_{target}.csv"
        if terms.exists():
            with st.expander("Most indicative terms per class"):
                t = pd.read_csv(terms)
                st.dataframe(
                    t.groupby("class")["term"].apply(lambda s: ", ".join(s.head(10))).reset_index(), hide_index=True, use_container_width=True
                )
    else:
        st.info("Evaluation reports not found; run `ticketclf train`.")
    with st.expander("Model card (JSON)"):
        st.code(json.dumps(meta, indent=2, default=str), language="json")

with tab_about:
    st.markdown(
        """
**What this tool does.** It suggests a queue and a priority for a support ticket and says how confident it is.
It does not act on tickets.

**When a person must review** (any of these):
- the text mentions security terms (breach, phishing, malware, unauthorised access, ...)
- the suggested priority is *high*
- the suggested queue is *Human Resources*
- the confidence is below the threshold chosen on validation data

**Data.** The model is trained on a *synthetic*, publicly available dataset of customer-support tickets
(CC BY-NC 4.0). Its labels were generated, not assigned by real service-desk agents, so performance on a real
organisation's tickets is unknown until it is retrained and evaluated on that organisation's data.

**Known limitations.** English only. Some queues overlap in meaning (Technical, Product and IT Support), and
priority is partly subjective, which caps achievable accuracy. Confidence scores are estimates, not guarantees.
Ticket text entered here is processed in memory and is not stored or logged.
"""
    )
