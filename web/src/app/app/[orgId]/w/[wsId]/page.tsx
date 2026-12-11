"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import DataTab from "@/components/triage/DataTab";
import InsightsTab from "@/components/triage/InsightsTab";
import ModelsTab from "@/components/triage/ModelsTab";
import SettingsTab from "@/components/triage/SettingsTab";
import TicketsTab from "@/components/triage/TicketsTab";
import { api, atLeast, type Job, type Org, type Workspace } from "@/lib/api";
import { useLoad, useQueryParam } from "@/lib/hooks";

const TABS = [["tickets", "Tickets"], ["data", "Data"], ["models", "Models"], ["insights", "Insights"], ["settings", "Settings"]] as const;
type Tab = (typeof TABS)[number][0];

export default function WorkspacePage() {
  const { orgId, wsId } = useParams<{ orgId: string; wsId: string }>();
  const base = `/api/orgs/${orgId}/workspaces/${wsId}`;
  const org = useLoad(() => api<Org>(`/api/orgs/${orgId}`), [orgId]);
  const ws = useLoad(() => api<Workspace>(base), [base]);
  const initial = useQueryParam("tab");
  const [chosen, setChosen] = useState<Tab | null>(null);
  const tab: Tab = chosen ?? (TABS.some(([t]) => t === initial) ? (initial as Tab) : "tickets");
  const select = (t: Tab) => {
    setChosen(t);
    window.history.replaceState(null, "", `?tab=${t}`);
  };

  // Follow background jobs from every tab; when one finishes, bump `version` so tabs reload their data.
  const jobs = useLoad(() => api<Job[]>(`${base}/jobs`), [base]);
  const [version, setVersion] = useState(0);
  const reloadWs = ws.reload, reloadJobs = jobs.reload;
  const active = !!jobs.data?.some((j) => j.status === "queued" || j.status === "running");
  const changed = useCallback(() => { reloadWs(); reloadJobs(); setVersion((v) => v + 1); }, [reloadWs, reloadJobs]);
  useEffect(() => {
    if (!active) return;
    const t = setInterval(reloadJobs, 2000);
    return () => clearInterval(t);
  }, [active, reloadJobs]);
  const wasActive = useRef(false);
  useEffect(() => {
    if (wasActive.current && !active) changed();
    wasActive.current = active;
  }, [active, changed]);

  if (ws.error) return <p className="error">{ws.error}</p>;
  if (!ws.data) return <p className="muted">Loading…</p>;
  const w = ws.data;
  const role = org.data?.role;
  const running = jobs.data?.find((j) => j.status === "queued" || j.status === "running");
  return (
    <>
      <div className="crumbs"><Link href="/app">Organisations</Link> / <Link href={`/app/${orgId}`}>{org.data?.name ?? "…"}</Link></div>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h1>{w.name}</h1>
        <span className="muted small">
          {running ? `${running.kind === "train" ? "Training a model" : "Classifying tickets"}…` : w.active_model ? <>Active model <code>{w.active_model.version}</code></> : "No active model"}
        </span>
      </div>
      {!w.active_model && (
        <div className="notice">
          No model is active, so new tickets are stored without suggestions. Upload labelled ticket history on the Data tab, train a model,
          then activate it on the Models tab.
        </div>
      )}
      <div className="tabs" role="tablist">
        {TABS.map(([t, label]) => <button key={t} role="tab" aria-selected={tab === t} onClick={() => select(t)}>{label}</button>)}
      </div>
      {tab === "tickets" && <TicketsTab ws={w} base={base} canWrite={atLeast(role, "analyst")} version={version} />}
      {tab === "data" && <DataTab ws={w} base={base} canWrite={atLeast(role, "analyst")} canManage={atLeast(role, "admin")} onChanged={changed} version={version} />}
      {tab === "models" && <ModelsTab ws={w} base={base} canWrite={atLeast(role, "analyst")} canManage={atLeast(role, "admin")} onChanged={changed} version={version} />}
      {tab === "insights" && <InsightsTab base={base} version={version} />}
      {tab === "settings" && <SettingsTab ws={w} base={base} orgId={orgId} canManage={atLeast(role, "admin")} onChanged={changed} />}
    </>
  );
}
