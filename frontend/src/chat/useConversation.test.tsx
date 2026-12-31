import { act, renderHook } from "@testing-library/react";
import { Activity, type ReactNode } from "react";
import { describe, expect, it } from "vitest";
import { createDeferredService } from "../test/deferredService.ts";
import type { AnswerService } from "./answerService.ts";
import { useConversation } from "./useConversation.ts";

function setUp(service: AnswerService) {
  const view = renderHook(() => useConversation(service));
  const ask = (question: string) => {
    act(() => {
      view.result.current.setDraft(question);
    });
    act(() => {
      view.result.current.send();
    });
  };
  return { ...view, ask };
}

describe("duplicates", () => {
  it("sends once when send is called twice before React re-renders", () => {
    const { service, calls } = createDeferredService();
    const { result } = setUp(service);
    act(() => {
      result.current.setDraft("Question");
    });

    act(() => {
      result.current.send();
      result.current.send();
    });

    expect(calls).toHaveLength(1);
    expect(result.current.messages).toHaveLength(2);
  });

  it("retries once when retry is called twice, and not while pending", async () => {
    const { service, calls, call } = createDeferredService();
    const { result, ask } = setUp(service);
    ask("First");
    await call(0).fail();

    act(() => {
      result.current.retry(2);
      result.current.retry(2);
    });
    expect(calls).toHaveLength(2);

    act(() => {
      result.current.retry(2);
    });
    ask("Second");
    expect(calls).toHaveLength(2);
    expect(result.current.draft).toBe("Second");
  });

  it("retries only failed or cancelled replies", async () => {
    const { service, calls, call } = createDeferredService();
    const { result, ask } = setUp(service);
    ask("First");
    await call(0).answer("Reply");

    act(() => {
      result.current.retry(1);
      result.current.retry(2);
      result.current.retry(99);
    });

    expect(calls).toHaveLength(1);
  });
});

describe("cancellation", () => {
  it("aborts the request on unmount and ignores a late reply", async () => {
    const { service, call } = createDeferredService();
    const { result, ask, unmount } = setUp(service);
    ask("Question");
    const { signal, answer } = call(0);
    expect(signal.aborted).toBe(false);

    unmount();
    expect(signal.aborted).toBe(true);
    const before = result.current.messages;
    await answer("Too late");

    expect(result.current.messages).toBe(before);
  });

  // <Activity> unmounts effects but keeps state, as Fast Refresh does.
  it.each(["answer", "fail"] as const)(
    "is not a failure, and a late %s cannot replace it or a retry",
    async (late) => {
      const { service, call } = createDeferredService();
      let mode: "visible" | "hidden" = "visible";
      const { result, rerender } = renderHook(() => useConversation(service), {
        wrapper: ({ children }: { children: ReactNode }) => (
          <Activity mode={mode}>{children}</Activity>
        ),
      });
      act(() => {
        result.current.setDraft("Question");
      });
      act(() => {
        result.current.send();
      });

      mode = "hidden";
      rerender();
      mode = "visible";
      rerender();
      expect(call(0).signal.aborted).toBe(true);
      expect(result.current.active?.status).toBe("cancelled");
      expect(result.current.status).toBe("The request was cancelled.");

      act(() => {
        result.current.retry(2);
      });
      await (late === "answer" ? call(0).answer("Stale") : call(0).fail());
      expect(result.current.active?.status).toBe("pending");
      // The stale reply must not release the duplicate guard either.
      act(() => {
        result.current.retry(2);
      });
      expect(() => call(2)).toThrow();

      await call(1).answer("Current");
      expect(result.current.active).toMatchObject({
        status: "complete",
        text: "Current",
      });
    },
  );

  it("treats a service's own AbortError as a failure", async () => {
    const { service, call } = createDeferredService();
    const { result, ask } = setUp(service);
    ask("Question");

    await call(0).fail(new DOMException("Timed out", "AbortError"));

    expect(result.current.active?.status).toBe("failed");
  });
});

it("fails when the service throws instead of rejecting", async () => {
  const { result, ask } = setUp({
    demonstration: false,
    ask: () => {
      throw new Error("broken");
    },
  });
  ask("Question");
  await act(() => Promise.resolve());

  expect(result.current.active?.status).toBe("failed");
});

it("never retries by itself", async () => {
  const { service, calls, call } = createDeferredService();
  const { ask } = setUp(service);
  ask("Question");
  await call(0).fail();
  await act(() => new Promise((resolve) => setTimeout(resolve, 50)));

  expect(calls).toHaveLength(1);
});
