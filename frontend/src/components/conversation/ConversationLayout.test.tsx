import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { ConversationLayout } from "./ConversationLayout.tsx";

it("keeps the composer outside the scrolling conversation", () => {
  render(
    <ConversationLayout composer={<button type="button">Ask</button>}>
      <p>A message</p>
    </ConversationLayout>,
  );

  const conversation = screen.getByRole("region", { name: "Conversation" });
  expect(conversation).toContainElement(screen.getByText("A message"));
  expect(conversation).not.toContainElement(screen.getByRole("button"));
  expect(conversation).toHaveAttribute("tabindex", "0");
});
