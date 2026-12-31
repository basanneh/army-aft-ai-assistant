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
    | { status: "complete"; text: string }
    | { status: "failed" }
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
  | { type: "answered"; id: number; text: string }
  | { type: "failed"; id: number }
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
        text: action.text,
      }));
    case "failed":
    case "cancelled":
      return replaceAssistant(
        conversation,
        id,
        ({ question, demonstration }) => ({
          id,
          role: "assistant",
          question,
          demonstration,
          status: action.type,
        }),
      );
  }
}
