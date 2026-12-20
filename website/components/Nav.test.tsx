import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import Nav from "./Nav";
import Hero from "./Hero";
import Footer from "./Footer";
import { DASHBOARD_URL } from "@/lib/links";

describe("Nav", () => {
  it("starts with a skip link to the main content", () => {
    render(<Nav />);
    expect(screen.getByRole("link", { name: "Skip to content" }).getAttribute("href")).toBe("#main");
  });
});

describe("dashboard link", () => {
  it("is hidden while no dashboard URL is set", () => {
    expect(DASHBOARD_URL).toBeNull();
    render(
      <>
        <Hero />
        <Footer />
      </>,
    );
    expect(screen.queryByRole("link", { name: /dashboard/i })).toBeNull();
  });
});
