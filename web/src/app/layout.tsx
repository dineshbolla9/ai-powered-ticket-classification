import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: { default: "Verenta Ticket Triage", template: "%s · Verenta Ticket Triage" },
  description: "Queue and priority suggestions for support tickets, trained on your own ticket history, with human review.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
