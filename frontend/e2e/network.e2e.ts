import { expect, test } from "./support/test.ts";

// Proves the protection against paid calls, layer by layer.

test("the page's server cannot reach any backend", async ({ request }) => {
  // Sent by the test itself, so nothing in the browser intercepts it.
  const response = await request.post("/api/v1/ask", {
    data: { question: "Must not arrive" },
  });
  expect(response.status()).toBeGreaterThanOrEqual(500);
  expect(await response.text()).not.toContain("rag_status");
});

test("unplanned questions and other requests are blocked and reported", async ({
  page,
  api,
  assistant,
}) => {
  await assistant.open();
  await assistant.send("Nobody planned an answer");
  await expect(assistant.reply().root).toContainText("could not be reached");
  const reached = await page.evaluate(() =>
    fetch("https://api.anthropic.com/v1/messages", { method: "POST" }).then(
      () => true,
      () => false,
    ),
  );
  expect(reached).toBe(false);
  // Taken here, or the fixture would fail this test for them.
  expect(api.takeBlocked()).toEqual([
    expect.stringMatching(/^POST http:\/\/127\.0\.0\.1:\d+\/api\/v1\/ask$/),
    "POST https://api.anthropic.com/v1/messages",
  ]);
});

test("even a request that is not intercepted stays on this computer", async ({
  page,
  assistant,
}) => {
  await assistant.open();
  await page.context().unrouteAll();
  const failed = page.waitForEvent("requestfailed");
  // An address reserved for documentation: it belongs to nobody.
  const reached = await page.evaluate(() =>
    fetch("http://192.0.2.1/", { mode: "no-cors" }).then(
      () => true,
      () => false,
    ),
  );
  expect(reached).toBe(false);
  expect((await failed).url()).toBe("http://192.0.2.1/");
});

test("the bundle has no credentials, server settings or simulated answers", async ({
  request,
}) => {
  const html = await (await request.get("/")).text();
  const files = Array.from(
    html.matchAll(/(?:src|href)="(\/assets\/[^"]+)"/g),
    (match) => match[1] ?? "",
  );
  expect(files.length).toBeGreaterThanOrEqual(2);
  for (const file of files) {
    const text = await (await request.get(file)).text();
    expect(text.length).toBeGreaterThan(1000);
    expect(text).not.toMatch(
      /sk-ant-|ANTHROPIC_|PGPASSWORD|AFT_API_PROXY_TARGET|127\.0\.0\.1|\/demo-error/,
    );
  }
});
