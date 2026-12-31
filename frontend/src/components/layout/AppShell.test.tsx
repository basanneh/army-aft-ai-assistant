import { act, fireEvent, render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { AppShell } from "./AppShell.tsx";

// The app cancels only when it unmounts, so this drives the shell directly.
it("holds back a cancellation while the menu is open, and skips stale news", async () => {
  const shell = (status: string) => (
    <AppShell currentView="assistant" status={status}>
      <p>Content</p>
    </AppShell>
  );
  const { rerender } = render(shell("Waiting for a reply…"));
  fireEvent.click(screen.getByRole("button", { name: "Menu" }));

  rerender(shell("The request failed. You can try again."));
  rerender(shell("The request was cancelled."));
  expect(screen.getByRole("status")).toHaveTextContent("Waiting for a reply…");

  fireEvent.click(screen.getByRole("button", { name: "Close" }));
  await act(() => Promise.resolve());

  expect(screen.getByRole("status")).toHaveTextContent(
    "The request was cancelled.",
  );
});
