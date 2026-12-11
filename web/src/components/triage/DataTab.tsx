"use client";

import { useRef, useState } from "react";
import { api, type Dataset, type Field, type Preview, type Workspace } from "@/lib/api";
import { bytes, num, when } from "@/lib/format";
import { useAction, useLoad } from "@/lib/hooks";

const FIELDS: { key: Field; label: string; hint: string }[] = [
  { key: "external_id", label: "Ticket ID", hint: "optional" },
  { key: "subject", label: "Subject", hint: "optional" },
  { key: "body", label: "Description", hint: "required" },
  { key: "queue", label: "Queue / category", hint: "required for training" },
  { key: "priority", label: "Priority", hint: "required for training" },
];
const STATUS: Record<string, string> = {
  uploaded: "check the column mapping", ready: "ready", queued: "classifying…", processed: "classified", failed: "failed",
};

export default function DataTab({ ws, base, canWrite, canManage, onChanged, version }: {
  ws: Workspace; base: string; canWrite: boolean; canManage: boolean; onChanged: () => void; version: number;
}) {
  const list = useLoad(() => api<Dataset[]>(`${base}/datasets`), [base, version]);
  const [kind, setKind] = useState<"labelled" | "batch">("labelled");
  const [file, setFile] = useState<File | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const act = useAction();
  const input = useRef<HTMLInputElement>(null);

  async function upload(e: React.FormEvent) {
    e.preventDefault();
    if (!file) return;
    const body = new FormData();
    body.append("kind", kind);
    body.append("file", file);
    const ds = await act.run(() => api<Dataset>(`${base}/datasets`, { method: "POST", body }));
    if (!ds) return;
    setFile(null);
    if (input.current) input.current.value = "";
    list.reload();
    setOpen(ds.id);
  }
  async function classify(d: Dataset) {
    if (await act.run(() => api(`${base}/datasets/${d.id}/classify`, { method: "POST" }).then(() => true))) { list.reload(); onChanged(); }
  }
  async function remove(d: Dataset) {
    if (!window.confirm(`Delete the uploaded file "${d.filename}"? Tickets already created from it are kept.`)) return;
    if (await act.run(() => api(`${base}/datasets/${d.id}`, { method: "DELETE" }).then(() => true))) { setOpen(null); list.reload(); }
  }
  const current = list.data?.find((d) => d.id === open);

  return (
    <>
      {canWrite && (
        <form className="card" onSubmit={upload}>
          <h2>Upload tickets</h2>
          <div className="grid cols-2">
            <div className="field">
              <label htmlFor="kind">What is in the file?</label>
              <select id="kind" value={kind} onChange={(e) => setKind(e.target.value as typeof kind)}>
                <option value="labelled">Labelled history: past tickets with their queue and priority (for training)</option>
                <option value="batch">New tickets to classify (no labels needed)</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="file">File (CSV or Excel .xlsx)</label>
              <input id="file" ref={input} type="file" accept=".csv,.xlsx" required onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
            </div>
          </div>
          <p className="hint">
            The original file is stored unchanged with its SHA-256 fingerprint. Use only ticket data your organisation is allowed to
            process for this purpose. Contact details in ticket text are masked before training and prediction.
          </p>
          {act.error && <p className="error">{act.error}</p>}
          <button className="primary" disabled={act.busy || !file}>Upload</button>
        </form>
      )}
      {current && <MappingCard key={current.id + current.status} base={base} ds={current} canWrite={canWrite} onSaved={() => list.reload()} onClose={() => setOpen(null)} />}
      <section className="card">
        <h2>Files</h2>
        {list.error && <p className="error">{list.error}</p>}
        {list.data?.length === 0 && <p className="muted">No files yet. Start with labelled history: a few hundred past tickets with the queue and priority they ended up with.</p>}
        {!!list.data?.length && (
          <div className="table-wrap">
            <table>
              <thead><tr><th>File</th><th>Use</th><th className="num">Rows</th><th>Status</th><th>Uploaded</th><th></th></tr></thead>
              <tbody>
                {list.data.map((d) => (
                  <tr key={d.id}>
                    <td>{d.filename}<div className="muted small">{bytes(d.size_bytes)} · <code title={d.sha256}>{d.sha256.slice(0, 10)}…</code></div></td>
                    <td>{d.kind === "labelled" ? "Training" : "Classify"}</td>
                    <td className="num">{num(d.rows_read)}</td>
                    <td>{d.original_deleted_at ? "original deleted (retention)" : STATUS[d.status] ?? d.status}{d.detail && <div className="muted small">{d.detail}</div>}</td>
                    <td>{when(d.created_at)}</td>
                    <td className="row" style={{ justifyContent: "flex-end" }}>
                      {!d.original_deleted_at && <button className="link small" onClick={() => setOpen(d.id)}>{d.mapping_confirmed ? "View" : "Check mapping"}</button>}
                      {canWrite && d.kind === "batch" && d.status === "ready" && (
                        <button className="small primary" disabled={act.busy || !ws.active_model} title={ws.active_model ? "" : "Activate a model first"} onClick={() => classify(d)}>Classify</button>
                      )}
                      {canManage && d.status !== "queued" && <button className="link small" style={{ color: "var(--danger)" }} onClick={() => remove(d)}>Delete</button>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}

function MappingCard({ base, ds, canWrite, onSaved, onClose }: { base: string; ds: Dataset; canWrite: boolean; onSaved: () => void; onClose: () => void }) {
  const [mapping, setMapping] = useState<Partial<Record<Field, string>>>(ds.mapping ?? {});
  const [previewKey, setPreviewKey] = useState(0);
  const preview = useLoad(() => api<Preview>(`${base}/datasets/${ds.id}/preview`), [base, ds.id, previewKey]);
  const act = useAction();
  const locked = !canWrite || !["uploaded", "ready", "failed"].includes(ds.status);
  const fields = ds.kind === "batch" ? FIELDS.filter((f) => f.key !== "queue" && f.key !== "priority") : FIELDS;

  async function save() {
    const clean = Object.fromEntries(Object.entries(mapping).filter(([, v]) => v));
    if (await act.run(() => api(`${base}/datasets/${ds.id}/mapping`, { method: "PUT", json: { mapping: clean } }).then(() => true))) {
      onSaved();
      setPreviewKey((k) => k + 1);
    }
  }
  const p = preview.data;
  return (
    <section className="card">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h2 style={{ margin: 0 }}>{ds.filename}</h2>
        <button className="link" onClick={onClose}>Close</button>
      </div>
      <p className="muted small">
        {ds.mapping_confirmed ? "Mapping confirmed." : "Check which column holds each field. The suggestion comes from the column names; nothing is used until you confirm it."}
        {" "}{ds.kind === "labelled" ? "Confirmed labelled files are used the next time a model is trained." : "After confirming, classify the file from the list below."}
      </p>
      <div className="grid kpis">
        {fields.map((f) => (
          <div className="field" key={f.key}>
            <label htmlFor={`m-${f.key}`}>{f.label}</label>
            <select id={`m-${f.key}`} disabled={locked} value={mapping[f.key] ?? ""} onChange={(e) => setMapping({ ...mapping, [f.key]: e.target.value })}>
              <option value="">(not in this file)</option>
              {ds.columns.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
            <p className="hint">{f.hint}</p>
          </div>
        ))}
      </div>
      {act.error && <p className="error">{act.error}</p>}
      {!locked && <button className="primary" disabled={act.busy} onClick={save}>{ds.mapping_confirmed ? "Save mapping" : "Confirm mapping"}</button>}
      {preview.error && <p className="error">{preview.error}</p>}
      {p && (
        <>
          <h3 style={{ marginTop: "1rem" }}>Preview (first {p.rows.length} of {num(p.rows_total)} rows)</h3>
          {p.empty_text_rows ? <p className="notice">{num(p.empty_text_rows)} {p.empty_text_rows === 1 ? "row has" : "rows have"} an empty description. {p.empty_text_rows === 1 ? "It is" : "They are"} skipped and counted, not deleted from the file.</p> : null}
          <div className="table-wrap">
            <table>
              <thead><tr><th className="num">Row</th>{fields.map((f) => <th key={f.key}>{f.label}</th>)}</tr></thead>
              <tbody>
                {p.rows.map((r, i) => (
                  <tr key={i}>
                    <td className="num muted">{r.source_row}</td>
                    {fields.map((f) => <td key={f.key} style={{ maxWidth: 320 }}>{String(r[f.key] ?? "").slice(0, 140) || <span className="muted">—</span>}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {Object.entries(p.label_counts).map(([field, counts]) => (
            <div key={field} style={{ marginTop: "0.75rem" }}>
              <h3>{field === "queue" ? "Queue" : "Priority"} values in the file</h3>
              <p className="small">{Object.entries(counts).map(([k, v]) => `${k}: ${num(v)}`).join(" · ")}</p>
            </div>
          ))}
        </>
      )}
    </section>
  );
}
