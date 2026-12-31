import { askQuestion } from "../api/client.ts";
import type { AnswerService } from "./answerService.ts";

/** Answers from the API. If it fails, so does the request: nothing stands in. */
export function createApiAnswerService(): AnswerService {
  return {
    demonstration: false,
    ask: async (question, signal) => {
      const response = await askQuestion(question, signal);
      return { text: response.answer, response };
    },
  };
}
