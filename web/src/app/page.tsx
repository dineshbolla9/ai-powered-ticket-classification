import Link from "next/link";
import Brand from "@/components/Brand";

export default function Home() {
  return (
    <div className="container" style={{ maxWidth: 860 }}>
      <header className="row" style={{ justifyContent: "space-between", margin: "1rem 0 3rem" }}>
        <Brand />
        <span className="row"><Link href="/login">Sign in</Link><Link className="button primary" href="/register">Create account</Link></span>
      </header>
      <h1 style={{ fontSize: "2.1rem" }}>Queue and priority suggestions for your support tickets, with a person in the loop</h1>
      <p className="muted" style={{ fontSize: "1.1rem" }}>
        Train a classifier on your own labelled ticket history, see exactly how well it does before you use it, and let it suggest
        a queue and priority for new tickets. Uncertain or sensitive tickets go to a review queue; every correction improves the next version.
      </p>
      <div className="grid cols-2" style={{ marginTop: "2rem" }}>
        <div className="card"><h3>Trained on your data</h3><p className="muted">Each workspace learns only from its own labelled tickets and reviewed decisions. Nothing is shared between organisations.</p></div>
        <div className="card"><h3>Honest evaluation</h3><p className="muted">Every model version reports accuracy, macro F1, per-class scores and a confusion matrix on held-out tickets, against a simple baseline. An admin decides whether to activate it.</p></div>
        <div className="card"><h3>Review where it matters</h3><p className="muted">Low-confidence, high-priority and security-related tickets are flagged for a person. Nothing is ever sent to the ticket&apos;s requester.</p></div>
        <div className="card"><h3>Fits your tools</h3><p className="muted">Add tickets in the browser, by CSV batch or through the API with an organisation key. Export every prediction and decision as CSV.</p></div>
      </div>
      <p className="muted small" style={{ marginTop: "2rem" }}>This is a pre-release product under development. There are no paid plans yet.</p>
      <footer className="footer">Verenta Ticket Triage · built and maintained by Dinesh Bolla ·{" "}
        <a href="https://github.com/dineshbolla9/ai-powered-ticket-classification">Source on GitHub</a></footer>
    </div>
  );
}
