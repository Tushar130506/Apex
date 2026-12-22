import type { Metadata } from "next";
import { Saira_Semi_Condensed, Public_Sans } from "next/font/google";
import "./globals.css";

const display = Saira_Semi_Condensed({
  variable: "--font-saira",
  subsets: ["latin"],
  weight: ["500", "700", "800"],
});

const body = Public_Sans({
  variable: "--font-public-sans",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "APEX: F1 race forecasting and pit-strategy simulation",
  description:
    "Win, podium and points probabilities for every Formula 1 driver, and Monte-Carlo pit strategy, each tested only on races it had not seen.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${display.variable} ${body.variable}`}>
      <body className="antialiased">{children}</body>
    </html>
  );
}
