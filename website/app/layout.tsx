import type { Metadata } from "next";
import { Libre_Bodoni, Hanken_Grotesk } from "next/font/google";
import "./globals.css";

const display = Libre_Bodoni({
  variable: "--font-bodoni",
  subsets: ["latin"],
  weight: ["400", "600"],
  display: "swap",
});

const body = Hanken_Grotesk({
  variable: "--font-hanken",
  subsets: ["latin"],
  weight: ["400", "600"],
  display: "swap",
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
