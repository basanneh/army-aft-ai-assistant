import { describe, expect, it } from "vitest";
import { DESTINATIONS, viewFromHash } from "./navigation.ts";

describe("viewFromHash", () => {
  it.each(DESTINATIONS)("maps $href to $id", ({ href, id }) => {
    expect(viewFromHash(href)).toBe(id);
  });

  it.each(["", "#", "#/unknown", "#about", "#/about/"])(
    "falls back to the assistant for %j",
    (hash) => {
      expect(viewFromHash(hash)).toBe("assistant");
    },
  );
});
