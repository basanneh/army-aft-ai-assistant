import type { Page, Request, Route } from "@playwright/test";
import type {
  AskResponse,
  ErrorCode,
  ErrorDetail,
} from "../../src/api/types.ts";
import { ERROR_STATUS } from "../../src/api/types.ts";
import { errorBody } from "./responses.ts";

type Answer = (route: Route) => Promise<void>;

const json = (status: number, body: unknown): Answer => {
  return (route) => route.fulfill({ status, json: body });
};

/** One planned answer to one request. */
export class PlannedAnswer {
  readonly answer: Promise<Answer>;
  readonly #resolve: (answer: Answer) => void;

  constructor() {
    const { promise, resolve } = Promise.withResolvers<Answer>();
    this.answer = promise;
    this.#resolve = resolve;
  }

  reply(response: AskResponse): void {
    this.#resolve(json(200, response));
  }

  /** An error of the API's own. */
  fail(code: ErrorCode, details?: ErrorDetail[]): void {
    this.#resolve(json(ERROR_STATUS[code] ?? 500, errorBody(code, details)));
  }

  /** Something that is not the API, such as a proxy in front of it. */
  raw(status: number, body: string, contentType = "text/html"): void {
    this.#resolve((route) => route.fulfill({ status, body, contentType }));
  }

  /** No response at all. */
  disconnect(): void {
    this.#resolve((route) => route.abort("connectionrefused"));
  }
}

/**
 * Answers `/api/v1/ask` as the test planned, one plan for each request.
 *
 * Every other request that does not load the page itself is blocked and
 * recorded, and so is a question without a plan. The `api` fixture fails the
 * test if any remain.
 */
export class FakeApi {
  /** Every question request that the page sent, in order. */
  readonly requests: Request[] = [];
  readonly #plans: PlannedAnswer[] = [];
  readonly #blocked: string[] = [];

  async install(page: Page, origin: string): Promise<void> {
    await page.context().route("**/*", async (route) => {
      const request = route.request();
      const url = new URL(request.url());
      if (url.origin === origin && !url.pathname.startsWith("/api/")) {
        await route.continue();
        return;
      }
      if (url.origin === origin && url.pathname === "/api/v1/ask") {
        this.requests.push(request);
        const plan = this.#plans.shift();
        if (plan !== undefined) {
          const answer = await plan.answer;
          // The page may have cancelled the request, or gone, in the meantime.
          await answer(route).catch(() => undefined);
          return;
        }
      }
      this.#blocked.push(`${request.method()} ${request.url()}`);
      await route.abort("blockedbyclient");
    });
  }

  /** Plans an answer that the test gives later, so the page keeps waiting. */
  hold(): PlannedAnswer {
    const plan = new PlannedAnswer();
    this.#plans.push(plan);
    return plan;
  }

  /** Plans a reply to the next question, given at once. */
  reply(response: AskResponse): void {
    this.hold().reply(response);
  }

  /** The questions sent so far. */
  get questions(): unknown[] {
    return this.requests.map((request) => {
      const body = request.postDataJSON() as { question?: unknown };
      return body.question;
    });
  }

  /** The requests blocked since the last call. */
  takeBlocked(): string[] {
    return this.#blocked.splice(0);
  }
}
