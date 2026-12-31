import { act } from "@testing-library/react";
import type { AskResponse } from "../api/types.ts";
import type { Answer, AnswerService } from "../chat/answerService.ts";

interface Call {
  question: string;
  signal: AbortSignal;
  /** Settle the request and let React update. */
  answer: (text: string, response?: AskResponse) => Promise<void>;
  fail: (error?: Error) => Promise<void>;
}

/** An answer service whose replies the test controls. Ignores cancellation. */
export function createDeferredService(demonstration = true) {
  const calls: Call[] = [];
  const service: AnswerService = {
    demonstration,
    ask: (question, signal) => {
      let resolve!: (answer: Answer) => void;
      let reject!: (error: Error) => void;
      const promise = new Promise<Answer>((onResolve, onReject) => {
        resolve = onResolve;
        reject = onReject;
      });
      const settle = (run: () => void) =>
        act(async () => {
          run();
          await promise.catch(() => undefined);
        });
      calls.push({
        question,
        signal,
        answer: (text, response) =>
          settle(() => {
            resolve({ text, response: response ?? null });
          }),
        fail: (error = new Error("SECRET DETAIL")) =>
          settle(() => {
            reject(error);
          }),
      });
      return promise;
    },
  };
  /** The nth request, counting from 0. */
  const call = (index: number): Call => {
    const found = calls[index];
    if (found === undefined) throw new Error(`No request ${String(index)}`);
    return found;
  };
  return { service, calls, call };
}
