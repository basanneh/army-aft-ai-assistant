import { afterEach, beforeEach, expect, it, vi } from "vitest";
import {
  createDemoAnswerService,
  DEMO_ANSWER,
  DEMO_ERROR_QUESTION,
} from "./demoAnswerService.ts";

const service = createDemoAnswerService(1000);

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

it("identifies itself as a demonstration", () => {
  expect(service.demonstration).toBe(true);
  expect(DEMO_ANSWER).toMatch(/simulated reply/);
  expect(DEMO_ANSWER).toMatch(/no publication was searched/);
});

it("answers after the delay", async () => {
  const answer = service.ask("Anything", new AbortController().signal);
  await vi.advanceTimersByTimeAsync(1000);
  await expect(answer).resolves.toEqual({
    text: DEMO_ANSWER,
    response: null,
  });
});

it.each([
  [DEMO_ERROR_QUESTION, true],
  [` ${DEMO_ERROR_QUESTION}`, false],
  [`${DEMO_ERROR_QUESTION} please`, false],
])("for %j, fails: %s", async (question, fails) => {
  const outcome = service.ask(question, new AbortController().signal).then(
    () => false,
    () => true,
  );
  await vi.advanceTimersByTimeAsync(1000);
  await expect(outcome).resolves.toBe(fails);
});

it("stops its timer and rejects when cancelled", async () => {
  const controller = new AbortController();
  const answer = service.ask("Anything", controller.signal);
  controller.abort();

  await expect(answer).rejects.toHaveProperty("name", "AbortError");
  expect(vi.getTimerCount()).toBe(0);
});

it("does not start when already cancelled", async () => {
  await expect(
    service.ask("Anything", AbortSignal.abort()),
  ).rejects.toHaveProperty("name", "AbortError");
  expect(vi.getTimerCount()).toBe(0);
});
