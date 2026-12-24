import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Sigmoix AI — Retail video analysis",
  description: "Private retail video uploads, analysis progress, detections and annotated results.",
  icons: {
    icon: "/favicon.svg",
    shortcut: "/favicon.svg",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased">{children}</body>
    </html>
  );
}
