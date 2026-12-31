import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { MobileNav } from "./MobileNav.tsx";

function openDrawer() {
  fireEvent.click(screen.getByRole("button", { name: "Menu" }));
  return screen.getByRole("dialog", { name: "Menu" });
}

describe("mobile navigation", () => {
  it("is closed until the menu button is pressed", () => {
    render(<MobileNav currentView="assistant" onOpenChange={vi.fn()} />);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();

    expect(openDrawer()).toBeVisible();
  });

  it("offers only the implemented destinations and marks the current one", () => {
    render(<MobileNav currentView="about" onOpenChange={vi.fn()} />);

    const links = within(openDrawer()).getAllByRole("link");

    expect(links.map((link) => link.textContent)).toEqual([
      "Assistant",
      "About",
    ]);
    expect(links[0]).not.toHaveAttribute("aria-current");
    expect(links[1]).toHaveAttribute("aria-current", "page");
  });

  it("closes with the close button", () => {
    render(<MobileNav currentView="assistant" onOpenChange={vi.fn()} />);
    const drawer = openDrawer();

    fireEvent.click(within(drawer).getByRole("button", { name: "Close" }));

    expect(drawer).not.toHaveAttribute("open");
  });

  it("closes when a destination is chosen, including the current one", () => {
    render(<MobileNav currentView="assistant" onOpenChange={vi.fn()} />);
    const drawer = openDrawer();

    fireEvent.click(within(drawer).getByRole("link", { name: "Assistant" }));

    expect(drawer).not.toHaveAttribute("open");
  });

  it("closes on a backdrop click but not on a click inside", () => {
    render(<MobileNav currentView="assistant" onOpenChange={vi.fn()} />);
    const drawer = openDrawer();

    fireEvent.click(within(drawer).getByText("Limited to one source"));
    expect(drawer).toHaveAttribute("open");

    fireEvent.click(drawer);
    expect(drawer).not.toHaveAttribute("open");
  });

  it("closes when the window becomes wide enough for the sidebar", () => {
    const query = Object.assign(window.matchMedia(""), { matches: false });
    vi.spyOn(window, "matchMedia").mockReturnValue(query);
    render(<MobileNav currentView="assistant" onOpenChange={vi.fn()} />);
    const drawer = openDrawer();

    Object.assign(query, { matches: true });
    act(() => {
      query.dispatchEvent(new Event("change"));
    });

    expect(drawer).not.toHaveAttribute("open");
  });
});
