"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useState } from "react";
import { api, atLeast, type Org, type Workspace } from "@/lib/api";
import { when } from "@/lib/format";
import { useAction, useLoad } from "@/lib/hooks";

export default function OrgHome() {
  const { orgId } = useParams<{ orgId: string }>();
  const router = useRouter();
  const org = useLoad(() => api<Org>(`/api/orgs/${orgId}`), [orgId]);
  const ws = useLoad(() => api<Workspace[]>(`/api/orgs/${orgId}/workspaces`), [orgId]);
  const [name, setName] = useState("");
  const create = useAction();
  const canManage = atLeast(org.data?.role, "admin");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    const w = await create.run(() => api<Workspace>(`/api/orgs/${orgId}/workspaces`, { method: "POST", json: { name } }));
    if (w) router.push(`/app/${orgId}/w/${w.id}?tab=data`);
  }

  if (org.error) return <p className="error">{org.error}</p>;
  return (
    <>
      <div className="crumbs"><Link href="/app">Organisations</Link></div>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h1>{org.data?.name ?? "…"}</h1>
        <span className="row">
          <span className="badge">your role: {org.data?.role}</span>
          <Link className="button" href={`/app/${orgId}/settings`}>Members & settings</Link>
        </span>
      </div>
      <h2>Workspaces</h2>
      {ws.error && <p className="error">{ws.error}</p>}
      {ws.data?.length === 0 && <p className="muted">No workspaces yet.{canManage ? " Create one for each support team or ticket system." : " Ask an admin to create one."}</p>}
      {!!ws.data?.length && (
        <div className="card">
          <table>
            <thead><tr><th>Name</th><th>Active model</th><th>Created</th></tr></thead>
            <tbody>
              {ws.data.map((w) => (
                <tr key={w.id}>
                  <td><Link href={`/app/${orgId}/w/${w.id}`}>{w.name}</Link></td>
                  <td>{w.active_model ? <code>{w.active_model.version}</code> : <span className="muted">none yet</span>}</td>
                  <td>{when(w.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {canManage && (
        <form className="card" onSubmit={submit} style={{ maxWidth: 520 }}>
          <h2>New workspace</h2>
          <div className="field"><label htmlFor="wsname">Name</label><input id="wsname" required maxLength={120} value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. IT service desk" /></div>
          <p className="hint">Each workspace has its own labelled data, models and tickets.</p>
          {create.error && <p className="error">{create.error}</p>}
          <button className="primary" disabled={create.busy}>Create workspace</button>
        </form>
      )}
    </>
  );
}
