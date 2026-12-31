import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App.tsx";

// jsdom changes the hash without a reliable synchronous event, so tests set
// the URL and send the event themselves.
function goTo(hash: string) {
  act(() => {
    window.history.replaceState(null, "", hash);
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  });
}

beforeEach(() => {
  window.history.replaceState(null, "", "/");
});

describe("application", () => {
  it.each(["#/", "#/about"])("has one of each landmark at %s", (hash) => {
    goTo(hash);
    render(<App />);

    expect(screen.getByRole("banner")).toBeInTheDocument();
    expect(screen.getByRole("main")).toBeInTheDocument();
    expect(screen.getByRole("contentinfo")).toBeInTheDocument();
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
  });

  it.each(["#/", "#/about"])(
    "says it is unofficial and limited to one publication at %s",
    (hash) => {
      goTo(hash);
      render(<App />);

      expect(screen.getByRole("banner")).toHaveTextContent("Unofficial");
      expect(screen.getByRole("contentinfo")).toHaveTextContent(
        /not affiliated with or endorsed by the U\.S\. Army/i,
      );
      expect(screen.getByRole("main")).toHaveTextContent("ATP 7-22.02");
      expect(screen.getByRole("main")).toHaveTextContent(
        /scores (and|or) standards/,
      );
    },
  );

  it("shows the full disclaimer on About", () => {
    goTo("#/about");
    render(<App />);

    expect(
      screen.getByRole("region", { name: "Disclaimer" }),
    ).toHaveTextContent(/not an official U\.S\. Army application/);
  });

  it("changes view, title and focus when the hash changes", () => {
    render(<App />);
    expect(document.title).toBe("Army Fitness AI Assistant");
    expect(
      screen.getByRole("region", { name: "Conversation" }),
    ).not.toHaveFocus();

    goTo("#/about");

    expect(
      screen.getByRole("heading", { level: 1, name: "About this assistant" }),
    ).toBeInTheDocument();
    expect(document.title).toBe("About | Army Fitness AI Assistant");
    expect(
      screen.getByRole("region", { name: "About this assistant" }),
    ).toHaveFocus();

    goTo("#/");

    expect(
      screen.getByRole("heading", { level: 1, name: "Assistant" }),
    ).toBeInTheDocument();
    expect(document.title).toBe("Army Fitness AI Assistant");
    expect(screen.getByRole("region", { name: "Conversation" })).toHaveFocus();
  });

  it.each([
    ["#/", "#/about", "About this assistant"],
    ["#/about", "#/", "Conversation"],
  ])(
    "closes an open drawer and focuses the view when the hash goes from %s to %s",
    (from, to, region) => {
      goTo(from);
      render(<App />);
      const menu = screen.getByRole("button", { name: "Menu" });
      menu.focus();
      fireEvent.click(menu);
      const drawer = screen.getByRole("dialog", { name: "Menu" });

      goTo(to);

      expect(drawer).not.toHaveAttribute("open");
      expect(screen.getByRole("region", { name: region })).toHaveFocus();
    },
  );

  it("returns focus to Menu when the drawer closes without navigation", () => {
    render(<App />);
    const menu = screen.getByRole("button", { name: "Menu" });
    menu.focus();
    fireEvent.click(menu);

    fireEvent.click(screen.getByRole("button", { name: "Close" }));

    expect(menu).toHaveFocus();
  });

  it("keeps the current view when the skip link is used", () => {
    goTo("#/about");
    render(<App />);

    fireEvent.click(screen.getByRole("link", { name: /skip to main/i }));

    expect(
      screen.getByRole("region", { name: "About this assistant" }),
    ).toHaveFocus();
    expect(window.location.hash).toBe("#/about");
  });

  it("enables the composer and warns about AI answers", () => {
    render(<App />);
    const form = screen.getByRole("form", { name: "Ask a question" });

    const input = within(form).getByRole("textbox", { name: "Your question" });
    expect(input).toBeEnabled();
    expect(input).toHaveAccessibleDescription(
      "AI answers can be wrong. Do not enter personal or sensitive information.",
    );
  });

  it("contains no images, logos or insignia", () => {
    const { container } = render(<App />);

    expect(container.querySelectorAll("img, svg, picture")).toHaveLength(0);
  });

  it("explains on About how questions are handled", () => {
    goTo("#/about");
    render(<App />);

    expect(
      screen.getByRole("region", { name: "Current status" }),
    ).toHaveTextContent(/does not know your earlier questions/);
    expect(
      screen.getByRole("region", { name: "Current status" }),
    ).toHaveTextContent(
      /does not show that the passage supports the statement, or that the statement is correct/,
    );
    expect(
      screen.getByRole("region", { name: "Your questions" }),
    ).toHaveTextContent(/Claude, an AI model from Anthropic/);
    expect(screen.getByRole("main")).not.toHaveTextContent(
      /simulated|demonstration/i,
    );
  });

  it("does not contact the API until a question is asked", () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");

    render(<App />);
    goTo("#/about");

    expect(fetchSpy).not.toHaveBeenCalled();
  });
});
