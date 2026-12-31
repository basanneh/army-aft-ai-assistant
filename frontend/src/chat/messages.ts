import type { AskResponse } from "../api/types.ts";
import type { Answer } from "./answerService.ts";
import type { FailureReason } from "./failures.ts";

export interface UserMessage {
  id: number;
  role: "user";
  text: string;
}

interface AssistantMessageBase {
  id: number;
  role: "assistant";
  /** The question this replies to, kept so that it can be asked again. */
  question: string;
  /** Whether the reply is simulated. */
  demonstration: boolean;
}

export type AssistantMessage = AssistantMessageBase &
  (
    | { status: "pending" }
    | { status: "complete"; text: string; response: AskResponse | null }
    | { status: "failed"; reason: FailureReason }
    | { status: "cancelled" }
  );

export type Message = UserMessage | AssistantMessage;

export interface Conversation {
  messages: readonly Message[];
  /** The assistant message that changed last. A retry can make it an old one. */
  activeId: number | null;
}

export const EMPTY_CONVERSATION: Conversation = {
  messages: [],
  activeId: null,
};

export type ConversationAction =
  | { type: "asked"; id: number; question: string; demonstration: boolean }
  | { type: "retried"; id: number; demonstration: boolean }
  | { type: "answered"; id: number; answer: Answer }
  | { type: "failed"; id: number; reason: FailureReason }
  | { type: "cancelled"; id: number };

function replaceAssistant(
  { messages }: Conversation,
  id: number,
  replace: (message: AssistantMessage) => AssistantMessage,
): Conversation {
  return {
    messages: messages.map((message) =>
      message.role === "assistant" && message.id === id
        ? replace(message)
        : message,
    ),
    activeId: id,
  };
}

export function conversationReducer(
  conversation: Conversation,
  action: ConversationAction,
): Conversation {
  const { id } = action;
  switch (action.type) {
    case "asked": {
      const { question, demonstration } = action;
      return {
        messages: [
          ...conversation.messages,
          { id, role: "user", text: question },
          {
            id: id + 1,
            role: "assistant",
            question,
            demonstration,
            status: "pending",
          },
        ],
        activeId: id + 1,
      };
    }
    case "retried":
      return replaceAssistant(conversation, id, ({ question }) => ({
        id,
        role: "assistant",
        question,
        demonstration: action.demonstration,
        status: "pending",
      }));
    case "answered":
      return replaceAssistant(conversation, id, (message) => ({
        ...message,
        status: "complete",
        text: action.answer.text,
        response: action.answer.response,
        // A backend running its own mock model is a demonstration too.
        demonstration:
          message.demonstration || action.answer.response?.provider === "mock",
      }));
    case "failed":
      return replaceAssistant(
        conversation,
        id,
        ({ question, demonstration }) => ({
          id,
          role: "assistant",
          question,
          demonstration,
          status: "failed",
          reason: action.reason,
        }),
      );
    case "cancelled":
      return replaceAssistant(
        conversation,
        id,
        ({ question, demonstration }) => ({
          id,
          role: "assistant",
          question,
          demonstration,
          status: "cancelled",
        }),
      );
  }
}
