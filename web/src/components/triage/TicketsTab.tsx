"use client";

import { useState } from "react";
import { api, qs, STATUS_LABEL, type Similar, type Ticket, type TicketStatus, type Workspace } from "@/lib/api";
import { pct, when } from "@/lib/format";
import { useAction, useLoad } from "@/lib/hooks";

interface Page { total: number; page: number; page_size: number; items: Ticket[] }
const PAGE_SIZE = 25;

export function StatusBadge({ s }: { s: TicketStatus }) {
  return <span className={`status ${s}`}>{STATUS_LABEL[s]}</span>;
}

export default function TicketsTab({ ws, base, canWrite, version }: { ws: Workspace; base: string; canWrite: boolean; version: number }) {
  const [status, setStatus] = useState<TicketStatus | "">("needs_review");
  const [q, setQ] = useState("");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [selected, setSelected] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const list = useLoad(
    () => api<Page>(`${base}/tickets${qs({ status: status || undefined, q: search || undefined, page: String(page), page_size: String(PAGE_SIZE) })}`),
    [base, status, search, page, version, tick],
  );
  const refresh = () => setTick((t) => t + 1);
  const pages = list.data ? Math.max(1, Math.ceil(list.data.total / PAGE_SIZE)) : 1;

  return (
    <>
      {canWrite && <NewTicket base={base} hasModel={!!ws.active_model} onCreated={(id) => { setStatus(""); setSearch(""); setQ(""); setPage(1); setSelected(id); refresh(); }} />}
      <div className="split">
        <section className="card">
          <form className="filters" onSubmit={(e) => { e.preventDefault(); setSearch(q.trim()); setPage(1); }}>
            <div className="field">
              <label htmlFor="st">Status</label>
              <select id="st" value={status} onChange={(e) => { setStatus(e.target.value as TicketStatus | ""); setPage(1); }}>
                <option value="needs_review">Needs review</option>
                <option value="suggested">Suggested</option>
                <option value="confirmed">Confirmed</option>
                <option value="unclassified">Not classified</option>
                <option value="">All tickets</option>
              </select>
            </div>
            <div className="field" style={{ flex: 1 }}>
              <label htmlFor="q">Search subject, text or ID</label>
              <input id="q" value={q} maxLength={200} onChange={(e) => setQ(e.target.value)} placeholder="e.g. VPN" />
            </div>
            <button>Search</button>
            <a className="button" href={`${base}/tickets/export.csv${qs({ status: status || undefined })}`} download>Export CSV</a>
          </form>
          {list.error && <p className="error">{list.error}</p>}
          {list.data && list.data.total === 0 && (
            <p className="muted">
              {status === "needs_review" && !search ? "Nothing is waiting for review." : "No tickets match."}
              {" "}Add a ticket above, upload a batch on the Data tab, or send tickets through the API.
            </p>
          )}
          {!!list.data?.items.length && (
            <div className="table-wrap">
              <table>
                <thead><tr><th>Ticket</th><th>Queue</th><th>Priority</th><th>Status</th></tr></thead>
                <tbody>
                  {list.data.items.map((t) => (
                    <tr key={t.id} className={`clickable${selected === t.id ? " selected" : ""}`} onClick={() => setSelected(t.id)}>
                      <td>
                        <div style={{ fontWeight: 550 }}>{t.subject || t.body.slice(0, 70)}</div>
                        <div className="muted small">{t.external_id ? `${t.external_id} · ` : ""}{when(t.created_at)}</div>
                      </td>
                      <td>{t.final_queue ?? t.predicted_queue ?? "—"}{t.queue_confidence != null && !t.final_queue && <div className="muted small">{pct(t.queue_confidence, 0)}</div>}</td>
                      <td>{t.final_priority ?? t.predicted_priority ?? "—"}</td>
                      <td><StatusBadge s={t.status} /></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {list.data && list.data.total > PAGE_SIZE && (
            <div className="pager small">
              <button disabled={page <= 1} onClick={() => setPage(page - 1)}>Previous</button>
              <span className="muted">Page {page} of {pages} · {list.data.total} tickets</span>
              <button disabled={page >= pages} onClick={() => setPage(page + 1)}>Next</button>
            </div>
          )}
        </section>
        <div>
          {selected ? (
            <TicketDetail key={`${selected}-${version}`} base={base} id={selected} canWrite={canWrite} onReviewed={refresh} onOpen={setSelected} />
          ) : (
            <section className="card"><p className="muted">Select a ticket to see the suggestion, why the model made it, and similar tickets.</p></section>
          )}
        </div>
      </div>
    </>
  );
}

function NewTicket({ base, hasModel, onCreated }: { base: string; hasModel: boolean; onCreated: (id: string) => void }) {
  const [open, setOpen] = useState(false);
  const [subject, setSubject] = useState("");
  const [body, setBody] = useState("");
  const [ext, setExt] = useState("");
  const act = useAction();
  async function submit(e: React.FormEvent) {
    e.preventDefault();
    const t = await act.run(() => api<Ticket>(`${base}/tickets`, { method: "POST", json: { subject, body, external_id: ext || null } }));
    if (t) { setSubject(""); setBody(""); setExt(""); setOpen(false); onCreated(t.id); }
  }
  if (!open) return <p><button className="primary" onClick={() => setOpen(true)}>Add a ticket</button></p>;
  return (
    <form className="card" onSubmit={submit}>
      <h2>Add a ticket</h2>
      {!hasModel && <p className="notice">No model is active: the ticket will be stored and classified once a model is activated.</p>}
      <div className="grid cols-2">
        <div className="field"><label htmlFor="sub">Subject</label><input id="sub" maxLength={500} value={subject} onChange={(e) => setSubject(e.target.value)} /></div>
        <div className="field"><label htmlFor="ext">Your ticket ID (optional)</label><input id="ext" maxLength={120} value={ext} onChange={(e) => setExt(e.target.value)} /></div>
      </div>
      <div className="field"><label htmlFor="body">Description</label><textarea id="body" required rows={5} maxLength={20000} value={body} onChange={(e) => setBody(e.target.value)} /></div>
      {act.error && <p className="error">{act.error}</p>}
      <div className="row"><button className="primary" disabled={act.busy}>{hasModel ? "Add and classify" : "Add ticket"}</button><button type="button" onClick={() => setOpen(false)}>Cancel</button></div>
    </form>
  );
}

function TicketDetail({ base, id, canWrite, onReviewed, onOpen }: { base: string; id: string; canWrite: boolean; onReviewed: () => void; onOpen: (id: string) => void }) {
  const d = useLoad(() => api<{ ticket: Ticket; similar: Similar[] }>(`${base}/tickets/${id}`), [base, id]);
  const labels = useLoad(() => api<{ queue: string[]; priority: string[] }>(`${base}/labels`), [base]);
  if (d.error) return <section className="card"><p className="error">{d.error}</p></section>;
  if (!d.data) return <section className="card"><p className="muted">Loading…</p></section>;
  const t = d.data.ticket;
  return (
    <section className="card stack">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h2 style={{ margin: 0 }}>{t.subject || "(no subject)"}</h2>
        <StatusBadge s={t.status} />
      </div>
      <p className="muted small" style={{ margin: 0 }}>{t.external_id ? `${t.external_id} · ` : ""}{t.source} · {when(t.created_at)}</p>
      <div className="ticket-body">{t.body}</div>
      {t.predicted_queue ? (
        <>
          <table>
            <thead><tr><th></th><th>Suggested</th><th>Confidence</th>{t.status === "confirmed" && <th>Decided</th>}</tr></thead>
            <tbody>
              <tr><th>Queue</th><td>{t.predicted_queue}</td><td className="num">{pct(t.queue_confidence, 0)}</td>{t.status === "confirmed" && <td>{t.final_queue}</td>}</tr>
              <tr><th>Priority</th><td>{t.predicted_priority}</td><td className="num">{pct(t.priority_confidence, 0)}</td>{t.status === "confirmed" && <td>{t.final_priority}</td>}</tr>
            </tbody>
          </table>
          {t.review_reasons.length > 0 && (
            <div className="notice"><strong>{t.status === "confirmed" ? "It was flagged for review because:" : "Why a person should check this:"}</strong><ul style={{ margin: "0.3rem 0 0", paddingLeft: "1.2rem" }}>{t.review_reasons.map((r) => <li key={r}>{r}</li>)}</ul></div>
          )}
          {!!t.evidence?.queue.length && (
            <div>
              <div className="small muted">Words that pointed to <strong>{t.predicted_queue}</strong></div>
              <div className="terms">{t.evidence.queue.map((e) => <span key={e.term} className="term" title={`weight ${e.contribution}`}>{e.term}</span>)}</div>
            </div>
          )}
          <p className="muted small" style={{ margin: 0 }}>Model {t.model_version}. Suggestions are not sent to the requester.</p>
        </>
      ) : (
        <p className="muted">Not classified yet: no model was active when this ticket arrived.</p>
      )}
      {canWrite && labels.data && <ReviewForm key={t.id + t.status} base={base} t={t} labels={labels.data} onDone={() => { d.reload(); onReviewed(); }} />}
      <div>
        <h3>Similar tickets</h3>
        {d.data.similar.length === 0 ? <p className="muted small">No similar tickets in this workspace yet.</p> : (
          <table>
            <tbody>
              {d.data.similar.map((s) => (
                <tr key={s.id} className="clickable" onClick={() => onOpen(s.id)}>
                  <td>{s.subject || "(no subject)"}<div className="muted small">{s.queue ?? "—"} · {s.priority ?? "—"} · {STATUS_LABEL[s.status]}</div></td>
                  <td className="num muted small">{pct(s.similarity, 0)} similar</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </section>
  );
}

function ReviewForm({ base, t, labels, onDone }: { base: string; t: Ticket; labels: { queue: string[]; priority: string[] }; onDone: () => void }) {
  const [queue, setQueue] = useState(t.final_queue ?? t.predicted_queue ?? "");
  const [priority, setPriority] = useState(t.final_priority ?? t.predicted_priority ?? "");
  const act = useAction();
  const queues = Array.from(new Set([...labels.queue, ...(queue ? [queue] : [])]));
  const priorities = Array.from(new Set([...labels.priority, ...(priority ? [priority] : [])]));
  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (await act.run(() => api(`${base}/tickets/${t.id}/review`, { method: "POST", json: { queue, priority } }).then(() => true))) onDone();
  }
  return (
    <form onSubmit={submit} className="stack" style={{ borderTop: "1px solid var(--border)", paddingTop: "0.75rem" }}>
      <h3 style={{ margin: 0 }}>{t.status === "confirmed" ? "Change the decision" : "Confirm or correct"}</h3>
      <div className="grid cols-2">
        <div className="field" style={{ margin: 0 }}>
          <label htmlFor="rq">Queue</label>
          <input id="rq" list="queues" required maxLength={120} value={queue} onChange={(e) => setQueue(e.target.value)} />
          <datalist id="queues">{queues.map((x) => <option key={x} value={x} />)}</datalist>
        </div>
        <div className="field" style={{ margin: 0 }}>
          <label htmlFor="rp">Priority</label>
          <input id="rp" list="priorities" required maxLength={120} value={priority} onChange={(e) => setPriority(e.target.value)} />
          <datalist id="priorities">{priorities.map((x) => <option key={x} value={x} />)}</datalist>
        </div>
      </div>
      <p className="hint" style={{ margin: 0 }}>Confirmed tickets are used as training data for the next model version.</p>
      {act.error && <p className="error">{act.error}</p>}
      <div><button className="primary" disabled={act.busy || !queue.trim() || !priority.trim()}>{t.status === "confirmed" ? "Save decision" : "Confirm"}</button></div>
    </form>
  );
}
