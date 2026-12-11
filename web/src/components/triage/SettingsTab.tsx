"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { api, type Workspace } from "@/lib/api";
import { useAction } from "@/lib/hooks";

export default function SettingsTab({ ws, base, orgId, canManage, onChanged }: { ws: Workspace; base: string; orgId: string; canManage: boolean; onChanged: () => void }) {
  const router = useRouter();
  const [name, setName] = useState(ws.name);
  const [queueAcc, setQueueAcc] = useState(String(Math.round(ws.queue_target_accuracy * 100)));
  const [prioAcc, setPrioAcc] = useState(String(Math.round(ws.priority_target_accuracy * 100)));
  const [retention, setRetention] = useState(ws.retention_days ? String(ws.retention_days) : "");
  const [msg, setMsg] = useState<string | null>(null);
  const [typed, setTyped] = useState("");
  const act = useAction();

  async function patch(body: Record<string, unknown>, done: string) {
    setMsg(null);
    if (await act.run(() => api(base, { method: "PATCH", json: body }).then(() => true))) { setMsg(done); onChanged(); }
  }
  async function remove(e: React.FormEvent) {
    e.preventDefault();
    if (await act.run(() => api(base, { method: "DELETE" }).then(() => true))) router.replace(`/app/${orgId}`);
  }

  if (!canManage) return <p className="muted">Only organisation admins can change workspace settings.</p>;
  return (
    <>
      {act.error && <p className="error" role="alert">{act.error}</p>}
      {msg && <p className="success">{msg}</p>}
      <form className="card" style={{ maxWidth: 640 }} onSubmit={(e) => { e.preventDefault(); patch({ name }, "Renamed."); }}>
        <h2>Name</h2>
        <div className="field"><input aria-label="Workspace name" required maxLength={120} value={name} onChange={(e) => setName(e.target.value)} /></div>
        <button className="primary" disabled={act.busy}>Rename</button>
      </form>

      <form className="card" style={{ maxWidth: 640 }} onSubmit={(e) => { e.preventDefault(); patch({ queue_target_accuracy: Number(queueAcc) / 100, priority_target_accuracy: Number(prioAcc) / 100 }, "Saved. The new targets apply to the next model you train."); }}>
        <h2>When to ask a person</h2>
        <p className="muted small">
          For each model version, the review threshold is the lowest confidence at which suggestions reached this accuracy on validation
          tickets. Suggestions below it go to the review queue. Higher targets send more tickets to review. High-priority and
          security-related tickets are always sent to review.
        </p>
        <div className="grid cols-2">
          <div className="field"><label htmlFor="qa">Queue accuracy target (%)</label><input id="qa" type="number" min={50} max={99} required value={queueAcc} onChange={(e) => setQueueAcc(e.target.value)} /></div>
          <div className="field"><label htmlFor="pa">Priority accuracy target (%)</label><input id="pa" type="number" min={50} max={99} required value={prioAcc} onChange={(e) => setPrioAcc(e.target.value)} /></div>
        </div>
        <button className="primary" disabled={act.busy}>Save targets</button>
      </form>

      <form className="card" style={{ maxWidth: 640 }} onSubmit={(e) => { e.preventDefault(); patch(retention ? { retention_days: Number(retention) } : { clear_retention: true }, "Retention saved."); }}>
        <h2>Retention of uploaded files</h2>
        <div className="field">
          <label htmlFor="ret">Delete original files after (days)</label>
          <input id="ret" type="number" min={1} max={3650} placeholder="keep until the workspace is deleted" value={retention} onChange={(e) => setRetention(e.target.value)} />
          <p className="hint">Checked hourly. Tickets and trained models stay until you delete them or the workspace. Once an original is deleted it cannot be re-mapped or used for training again.</p>
        </div>
        <button className="primary" disabled={act.busy}>Save retention</button>
      </form>

      <form className="card" style={{ maxWidth: 640 }} onSubmit={remove}>
        <h2>Delete workspace</h2>
        <p className="muted small">Permanently deletes the uploaded files, models, tickets and job history of this workspace. This cannot be undone.</p>
        <div className="field"><label htmlFor="d">Type the workspace name to confirm</label><input id="d" value={typed} onChange={(e) => setTyped(e.target.value)} /></div>
        <button className="danger" disabled={act.busy || typed !== ws.name}>Delete workspace</button>
      </form>
    </>
  );
}
