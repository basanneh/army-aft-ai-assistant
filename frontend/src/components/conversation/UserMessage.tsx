import type { UserMessage as UserMessageModel } from "../../chat/messages.ts";

export function UserMessage({ message }: { message: UserMessageModel }) {
  return (
    <div className="ml-auto w-fit max-w-[85%] rounded-lg bg-brand-100 px-4 py-3 text-brand-950">
      <p className="text-sm font-semibold text-brand-800">You</p>
      <p className="mt-1 wrap-anywhere whitespace-pre-wrap">{message.text}</p>
    </div>
  );
}
