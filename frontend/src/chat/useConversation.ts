import { useEffect, useReducer, useRef, useState } from "react";
import type { AnswerService } from "./answerService.ts";
import {
  type AssistantMessage,
  conversationReducer,
  EMPTY_CONVERSATION,
  type Message,
} from "./messages.ts";
import { AnswerError, needsNewQuestion } from "./failures.ts";
import { describeOutcome } from "./outcomes.ts";
import { checkQuestion, isBlank } from "./question.ts";

export interface ConversationControls {
  messages: readonly Message[];
  /** The assistant message that changed last, if any. */
  active: AssistantMessage | null;
  pending: boolean;
  /** What happened last, for display and announcement. Empty at first. */
  status: string;
  /** Whether new answers will be simulated. */
  demonstration: boolean;
  draft: string;
  setDraft: (draft: string) => void;
  /** Sends the draft. Does nothing if it is invalid or a request is pending. */
  send: () => void;
  /** Asks a question again, if that could help. Only the user starts this. */
  retry: (id: number) => void;
}

interface Request {
  id: number;
  controller: AbortController;
}

/** The conversation, held in memory only: a reload clears it. */
export function useConversation(service: AnswerService): ConversationControls {
  const [{ messages, activeId }, dispatch] = useReducer(
    conversationReducer,
    EMPTY_CONVERSATION,
  );
  const [draft, setDraft] = useState("");
  const nextId = useRef(1);
  // A ref, not state: it must block a second click before React re-renders.
  const current = useRef<Request | null>(null);

  // Cancel on unmount. The dispatch matters only when React keeps the state and
  // re-runs effects (Fast Refresh): the message must not stay pending forever.
  useEffect(
    () => () => {
      const request = current.current;
      if (request === null) return;
      current.current = null;
      request.controller.abort();
      dispatch({ type: "cancelled", id: request.id });
    },
    [],
  );

  async function request(id: number, question: string): Promise<void> {
    const controller = new AbortController();
    current.current = { id, controller };
    // Whether this request was cancelled is decided by our own signal, not by
    // the error: a service may ignore the signal, or fail with an AbortError of
    // its own (a timeout, for example), which is an ordinary failure.
    try {
      const answer = await service.ask(question, controller.signal);
      if (controller.signal.aborted) return;
      dispatch({ type: "answered", id, answer });
    } catch (error) {
      if (controller.signal.aborted) return;
      const reason = error instanceof AnswerError ? error.reason : "unknown";
      dispatch({ type: "failed", id, reason });
      // Give the question back to be corrected, unless another was begun.
      if (needsNewQuestion(reason)) {
        setDraft((now) => (isBlank(now) ? question : now));
      }
    }
    current.current = null;
  }

  const activeMessage = messages.find(({ id }) => id === activeId);
  const active = activeMessage?.role === "assistant" ? activeMessage : null;
  return {
    messages,
    active,
    status: active === null ? "" : describeOutcome(active).status,
    pending: messages.some(
      (message) => message.role === "assistant" && message.status === "pending",
    ),
    demonstration: service.demonstration,
    draft,
    setDraft,
    send: () => {
      if (current.current !== null || checkQuestion(draft) !== null) return;
      const id = nextId.current;
      nextId.current += 2;
      const { demonstration } = service;
      dispatch({ type: "asked", id, question: draft, demonstration });
      setDraft("");
      void request(id + 1, draft);
    },
    retry: (id) => {
      const message = messages.find((candidate) => candidate.id === id);
      if (current.current !== null || message?.role !== "assistant") return;
      if (!describeOutcome(message).canRetry) return;
      dispatch({ type: "retried", id, demonstration: service.demonstration });
      void request(id, message.question);
    },
  };
}
