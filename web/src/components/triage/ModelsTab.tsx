"use client";

import { useState } from "react";
import { api, type ModelReport, type ModelSummary, type TargetReport, type Workspace } from "@/lib/api";
import { num, pct, when } from "@/lib/format";
import { useAction, useLoad } from "@/lib/hooks";

export default function ModelsTab({ base, canWrite, canManage, onChanged, version }: {
  ws: Workspace; base: string; canWrite: boolean; canManage: boolean; onChanged: () => void; version: number;
}) {
  const list = useLoad(() => api<ModelSummary[]>(`${base}/models`), [base, version]);
  const [open, setOpen] = useState<string | null>(null);
  const act = useAction();
  const training = list.data?.some((m) => m.status === "training");
  const shown = open ?? list.data?.find((m) => m.status !== "training")?.id ?? null;

  async function train() {
    if (await act.run(() => api(`${base}/models/train`, { method: "POST" }).then(() => true))) { list.reload(); onChanged(); }
  }
  return (
    <>
      <section className="card">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h2 style={{ margin: 0 }}>Model versions</h2>
          {canWrite && <button className="primary" disabled={act.busy || training} onClick={train}>{training ? "Training…" : "Train a new version"}</button>}
        </div>
        <p className="muted small">
          Training uses every labelled file with a confirmed mapping plus every ticket a person has confirmed. Each version is evaluated on
          tickets it never saw. Activating a version is a separate decision.
        </p>
        {act.error && <p className="error">{act.error}</p>}
        {list.error && <p className="error">{list.error}</p>}
        {list.data?.length === 0 && <p className="muted">No models yet.</p>}
        {!!list.data?.length && (
          <div className="table-wrap">
            <table>
              <thead><tr><th>Version</th><th>Status</th><th className="num">Tickets used</th><th className="num">Queue macro F1</th><th className="num">Priority macro F1</th><th>Trained</th></tr></thead>
              <tbody>
                {list.data.map((m) => (
                  <tr key={m.id} className={`clickable${shown === m.id ? " selected" : ""}`} onClick={() => setOpen(m.id)}>
                    <td><code>{m.version ?? "—"}</code>{m.is_active && <span className="badge ok" style={{ marginLeft: 8 }}>active</span>}</td>
                    <td>{m.status === "failed" ? <span className="error" style={{ margin: 0 }}>failed</span> : m.status}</td>
                    <td className="num">{num(m.rows_used)}</td>
                    <td className="num">{m.queue_f1_macro == null ? "—" : m.queue_f1_macro.toFixed(3)}</td>
                    <td className="num">{m.priority_f1_macro == null ? "—" : m.priority_f1_macro.toFixed(3)}</td>
                    <td>{when(m.finished_at ?? m.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
      {shown && <Report key={`${shown}-${version}`} base={base} id={shown} canManage={canManage} onActivated={() => { list.reload(); onChanged(); }} />}
    </>
  );
}

function Report({ base, id, canManage, onActivated }: { base: string; id: string; canManage: boolean; onActivated: () => void }) {
  const r = useLoad(() => api<{ summary: ModelSummary; report: ModelReport | null }>(`${base}/models/${id}`), [base, id]);
  const act = useAction();
  if (r.error) return <p className="error">{r.error}</p>;
  if (!r.data) return <p className="muted">Loading…</p>;
  const { summary: s, report } = r.data;
  if (s.status === "failed") return <section className="card"><h2>Training failed</h2><p className="error">{s.error}</p></section>;
  if (!report) return null;
  const weak = (["queue", "priority"] as const).filter((t) => !report.targets[t].beats_baseline);

  async function activate() {
    const warn = weak.length ? `\n\nWarning: the ${weak.join(" and ")} model does not beat the simple baseline.` : "";
    if (!window.confirm(`Use version ${s.version} for new tickets?${warn}`)) return;
    if (await act.run(() => api(`${base}/models/${id}/activate`, { method: "POST" }).then(() => true))) { r.reload(); onActivated(); }
  }
  const d = report.data;
  return (
    <section className="card stack">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h2 style={{ margin: 0 }}>Evaluation of <code>{report.version}</code></h2>
        {canManage && !s.is_active && <button className="primary" disabled={act.busy} onClick={activate}>Activate this version</button>}
        {s.is_active && <span className="badge ok">active since {when(s.activated_at)}</span>}
      </div>
      {act.error && <p className="error">{act.error}</p>}
      {weak.length > 0 && <div className="notice">The {weak.join(" and ")} model is no more accurate than always choosing the most common value. More, or more consistent, labelled tickets are needed before relying on it.</div>}
      <p className="small">
        {num(d.rows_in)} labelled tickets in, {num(d.rows_used)} used ({num(d.split_sizes.train)} training, {num(d.split_sizes.validation)} validation,{" "}
        {num(d.split_sizes.test)} test). Left out: {num(Number(d.dropped_unlabelled))} without labels, {num(Number(d.dropped_too_short))} too short,{" "}
        {num(Number(d.dropped_exact_duplicates))} duplicates, {num(Number(d.dropped_conflicting_duplicates))} duplicates with conflicting labels,{" "}
        {num(Number(d.dropped_rare_class_rows))} in classes with fewer than {String(d.min_per_class)} examples.
        {" "}Sources: {report.sources.datasets.map((x) => `${x.filename} (${num(x.rows)})`).join(", ") || "none"}; {num(report.sources.confirmed_tickets)} confirmed tickets.
      </p>
      {Object.entries(d.excluded_rare_classes).map(([t, classes]) => (
        <p key={t} className="muted small">Too rare to learn ({t}): {Object.entries(classes).map(([k, v]) => `${k} (${v})`).join(", ")}</p>
      ))}
      <TargetSection title="Queue" t={report.targets.queue} />
      <TargetSection title="Priority" t={report.targets.priority} />
    </section>
  );
}

function TargetSection({ title, t }: { title: string; t: TargetReport }) {
  const rows: [string, keyof TargetReport["test"]][] = [["Accuracy", "accuracy"], ["Macro precision", "precision_macro"], ["Macro recall", "recall_macro"], ["Macro F1", "f1_macro"]];
  const maxCell = Math.max(1, ...t.confusion_matrix_test.matrix.flat());
  return (
    <div style={{ borderTop: "1px solid var(--border)", paddingTop: "0.75rem" }}>
      <h3>{title}</h3>
      <div className="grid cols-2">
        <div>
          <table>
            <thead><tr><th>Test set</th><th className="num">This model</th><th className="num">Baseline</th></tr></thead>
            <tbody>
              {rows.map(([label, k]) => (
                <tr key={k}><td>{label}</td><td className="num">{t.test[k].toFixed(3)}</td><td className="num muted">{t.baseline_majority_test[k].toFixed(3)}</td></tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">Baseline: always predict the most common {title.toLowerCase()} in the training data.</p>
        </div>
        <div className="small stack">
          <div>
            <strong>Human review: </strong>
            {t.always_review
              ? `no confidence level reached ${pct(t.target_accuracy, 0)} accuracy on validation tickets, so every ${title.toLowerCase()} suggestion is sent for review.`
              : `suggestions below ${pct(t.review_threshold, 0)} confidence go to review (chosen on validation tickets for ${pct(t.target_accuracy, 0)} accuracy). On the test set ${pct(t.test_share_without_review, 0)} of tickets were above it, and ${t.test_accuracy_without_review == null ? "—" : pct(t.test_accuracy_without_review, 1)} of those were right.`}
          </div>
          <div><strong>Calibration error</strong> (ECE): {t.calibration_ece_test.toFixed(3)}. Lower means confidence scores match real accuracy better.</div>
          <div><strong>Speed:</strong> {t.latency.single_ms_p50.toFixed(2)} ms per ticket (median), {num(t.latency.batch_tickets_per_s)} tickets/s in batches, on this server.</div>
        </div>
      </div>
      <details style={{ marginTop: "0.5rem" }}>
        <summary>Per-class scores and confusion matrix</summary>
        <div className="table-wrap" style={{ marginTop: "0.5rem" }}>
          <table>
            <thead><tr><th>Class</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">F1</th><th className="num">Test tickets</th></tr></thead>
            <tbody>{t.per_class_test.map((c) => <tr key={c.class}><td>{c.class}</td><td className="num">{c.precision.toFixed(3)}</td><td className="num">{c.recall.toFixed(3)}</td><td className="num">{c.f1.toFixed(3)}</td><td className="num">{c.support}</td></tr>)}</tbody>
          </table>
        </div>
        <p className="muted small">Rows: actual class. Columns: predicted class. Darker cells hold more tickets.</p>
        <div className="table-wrap">
          <table className="confusion">
            <thead><tr><th></th>{t.confusion_matrix_test.labels.map((l) => <th key={l} title={l}>{l.slice(0, 12)}</th>)}</tr></thead>
            <tbody>
              {t.confusion_matrix_test.matrix.map((row, i) => (
                <tr key={i}>
                  <th style={{ textAlign: "right" }}>{t.confusion_matrix_test.labels[i]}</th>
                  {row.map((v, j) => (
                    <td key={j} title={`actual ${t.confusion_matrix_test.labels[i]}, predicted ${t.confusion_matrix_test.labels[j]}: ${v}`}
                      style={{ background: v ? `color-mix(in srgb, var(--accent) ${Math.round((v / maxCell) * 70) + 8}%, transparent)` : undefined, fontWeight: i === j ? 650 : undefined, color: v / maxCell > 0.5 ? "var(--accent-text)" : undefined }}>{v}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}
