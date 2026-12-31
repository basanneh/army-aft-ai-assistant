import type { Locator, Page } from "@playwright/test";

/** What a user sees of the application, found by role, name and text. */
export class Assistant {
  readonly page: Page;
  readonly question: Locator;
  readonly ask: Locator;
  readonly problem: Locator;
  /** The live region. Not the visible line with the same words. */
  readonly status: Locator;
  readonly conversation: Locator;
  /** The questions and replies, in order. */
  readonly messages: Locator;

  constructor(page: Page) {
    this.page = page;
    this.question = page.getByRole("textbox", { name: "Your question" });
    this.ask = page.getByRole("button", { name: "Ask", exact: true });
    this.problem = page.getByRole("alert");
    this.status = page.getByRole("status");
    this.conversation = page.getByRole("region", { name: "Conversation" });
    // The only selector by element: source lists have list items as well.
    this.messages = this.conversation.locator("ol > li");
  }

  async open(hash = "#/"): Promise<void> {
    await this.page.goto(`/${hash}`);
    await this.page.getByRole("main").waitFor();
  }

  async send(question: string): Promise<void> {
    await this.question.fill(question);
    await this.question.press("Enter");
  }

  /** The nth reply, from 0. */
  reply(index = 0): Reply {
    return new Reply(this.messages.nth(index * 2 + 1));
  }

  /** Changes view as a user does, whatever the window's width. */
  async goTo(view: "Assistant" | "About"): Promise<void> {
    const menu = this.page.getByRole("button", { name: "Menu" });
    if (await menu.isVisible()) await menu.click();
    await this.page.getByRole("link", { name: view, exact: true }).click();
  }
}

export class Reply {
  readonly root: Locator;
  readonly retry: Locator;

  constructor(root: Locator) {
    this.root = root;
    this.retry = root.getByRole("button", { name: "Try again" });
  }

  /** The nth `[Source id]` in the answer, from 0. */
  reference(id: number, index = 0): Locator {
    return this.root
      .getByRole("button", { name: `[Source ${String(id)}]` })
      .nth(index);
  }

  source(id: number): Locator {
    return this.root.getByRole("group", { name: `Source ${String(id)}` });
  }

  back(id: number): Locator {
    return this.source(id).getByRole("button", { name: "Back to answer" });
  }

  details(id: number): Locator {
    return this.source(id).getByText("Technical details");
  }
}
