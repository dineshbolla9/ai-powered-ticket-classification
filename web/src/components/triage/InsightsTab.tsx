"use client";

import { BarChart, ChartCard, DataTable, LineChart } from "@/components/Charts";
import { api, STATUS_LABEL, type TicketStatus } from "@/lib/api";
import { num, pct } from "@/lib/format";
import { useLoad } from "@/lib/hooks";

interface Stats {
  total: number; by_status: Record<TicketStatus, number>;
  by_model: { model_version: string; tickets: number; sent_to_review: number; reviewed: number; queue_agreement: number | null; priority_agreement: number | null }[];
  by_queue: { queue: string; tickets: number }[]; daily: { day: string; tickets: number }[]; note: string;
}

export default function InsightsTab({ base, version }: { base: string; version: number }) {
  const s = useLoad(() => api<Stats>(`${base}/stats`), [base, version]);
  if (s.error) return <p className="error">{s.error}</p>;
  if (!s.data) return <p className="muted">Loading…</p>;
  const d = s.data;
  if (d.total === 0) return <section className="card"><p className="muted">No tickets yet. Statistics appear once tickets are added or classified.</p></section>;
  const statuses = Object.keys(STATUS_LABEL) as TicketStatus[];
  return (
    <>
      <div className="grid kpis">
        <div className="tile"><div className="label">Tickets</div><div className="value">{num(d.total)}</div></div>
        {statuses.map((k) => <div className="tile" key={k}><div className="label">{STATUS_LABEL[k]}</div><div className="value">{num(d.by_status[k])}</div></div>)}
      </div>
      <div className="grid cols-2" style={{ marginTop: "1rem" }}>
        <ChartCard
          title="Tickets per day (last 30 days)"
          caption="By the day each ticket was added."
          chart={<LineChart rows={d.daily} x="day" series={[{ key: "tickets", label: "Tickets", color: "var(--accent)", format: (v) => num(v) }]} yFormat={(v) => num(v)} />}
          table={<DataTable rows={d.daily} columns={[{ key: "day", label: "Day" }, { key: "tickets", label: "Tickets", num: true }]} />}
        />
        <ChartCard
          title="Tickets by queue"
          caption="The confirmed queue where a person reviewed the ticket, otherwise the suggestion."
          chart={<BarChart rows={d.by_queue} label="queue" value="tickets" format={(v) => num(v)} color="var(--accent)" />}
          table={<DataTable rows={d.by_queue} columns={[{ key: "queue", label: "Queue" }, { key: "tickets", label: "Tickets", num: true }]} />}
        />
      </div>
      <section className="card">
        <h2>How often people kept the suggestion</h2>
        <p className="muted small">{d.note}</p>
        <DataTable
          rows={d.by_model}
          columns={[
            { key: "model_version", label: "Model version" },
            { key: "tickets", label: "Tickets", num: true },
            { key: "sent_to_review", label: "Waiting for review", num: true },
            { key: "reviewed", label: "Reviewed", num: true },
            { key: "queue_agreement", label: "Queue kept", num: true, format: (v: number | null) => pct(v, 0) },
            { key: "priority_agreement", label: "Priority kept", num: true, format: (v: number | null) => pct(v, 0) },
          ]}
        />
      </section>
    </>
  );
}
