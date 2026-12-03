import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import App from "./App.tsx";

describe("landing page", () => {
  it("shows the application name as the only top-level heading", () => {
    render(<App />);

    const headings = screen.getAllByRole("heading", { level: 1 });
    expect(headings).toHaveLength(1);
    expect(headings[0]).toHaveTextContent("Army Fitness AI Assistant");
  });

  it("describes the application", () => {
    render(<App />);

    expect(
      screen.getByText(/Army Fitness Test \(AFT\) and Holistic Health/),
    ).toBeInTheDocument();
  });

  it("reports that the frontend is initialized", () => {
    render(<App />);

    const status = screen.getByRole("region", { name: "Frontend status" });
    expect(status).toHaveTextContent(/initialized/i);
  });

  it("states that backend integration is planned for a future sprint", () => {
    render(<App />);

    const backend = screen.getByRole("region", { name: "Backend integration" });
    expect(backend).toHaveTextContent(/planned for a future sprint/i);
  });

  it("shows the independent-project disclaimer in the footer", () => {
    render(<App />);

    const footer = screen.getByRole("contentinfo");
    expect(
      within(footer).getByText(/not an official U\.S\. Army application/),
    ).toBeInTheDocument();
    expect(footer).toHaveTextContent(/not affiliated with or endorsed by/);
  });

  it("uses header, main and footer landmarks", () => {
    render(<App />);

    expect(screen.getByRole("banner")).toBeInTheDocument();
    expect(screen.getByRole("main")).toBeInTheDocument();
    expect(screen.getByRole("contentinfo")).toBeInTheDocument();
  });

  it("contains no images, logos or insignia", () => {
    const { container } = render(<App />);

    expect(screen.queryAllByRole("img")).toHaveLength(0);
    expect(container.querySelectorAll("img, svg, picture")).toHaveLength(0);
  });

  it("does not contact a backend", () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");

    render(<App />);

    expect(fetchSpy).not.toHaveBeenCalled();
  });
});
