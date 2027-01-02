# Browser tests

[Playwright](https://playwright.dev/) runs these tests against the **production
build** in real browser engines. They cover what the Vitest tests cannot: layout,
scrolling, focus, keyboard use and the modal menu.

| Command (from `frontend/`)     | What it runs                                                         | Needs                               |
| ------------------------------ | -------------------------------------------------------------------- | ----------------------------------- |
| `npm run test:e2e`             | Chromium, Firefox, and Chromium imitating a phone                    | `npx playwright install`, see below |
| `npm run test:e2e:webkit`      | WebKit, and WebKit imitating an iPhone, in Playwright's Docker image | Docker                              |
| `npm run test:e2e:integration` | Opt-in: real FastAPI, PostgreSQL and retrieval, with a mock AI model | The local database, see below       |

Extra arguments go to Playwright. For the npm scripts, put them after `--`:

```bash
npx playwright install chromium firefox          # once, and after an upgrade
npm run test:e2e -- citations                    # one file
npm run test:e2e -- --workers=2                  # on a busy computer
npx playwright test --project=firefox layout     # one browser
npx playwright show-report                       # the last report
npx playwright show-trace test-results/…/trace.zip
```

Each command builds the application itself, so it never tests an old build.
WebKit has a script of its own because it needs system libraries that only an
administrator can install. With them (`sudo npx playwright install-deps webkit`)
`npx playwright test --project=webkit` works without Docker.

The container builds into a `dist/` of its own, so yours stays unchanged. If you
have none, the script first creates an empty one that belongs to you. Otherwise
Docker would create it as root, and later builds would fail.

## No paid calls

`npm run preview` normally forwards `/api/` to port 8000, which could be a
developer's backend with a real API key. These tests cannot reach it:

| Layer                | What it does                                                                                               |
| -------------------- | ---------------------------------------------------------------------------------------------------------- |
| Test ports           | 4273 (browser suite), 4274 and 8273 (integration). If one is taken, the run **stops**; it never reuses it  |
| Page server          | Forwards `/api/` to a port where nothing can listen. The integration suite uses its own API instead        |
| Every request        | Only planned questions are answered. Any other request is blocked and **fails the test**                   |
| Everything else      | Goes to a proxy that does not exist, so a request that was not intercepted still cannot leave the computer |
| WebKit container     | Has no network at all                                                                                      |
| Integration API      | Creates no Claude client, removes Anthropic settings, and refuses connections to other computers           |
| Integration database | Must be on this computer. Transactions are read-only by default, which is checked at startup (see below)   |

The read-only default prevents accidental writes only. It is a session setting, not a
permission: the database role could still write.

`network.e2e.ts` checks the browser layers. The integration tests also check that
every answer came from the `mock` provider.

## How the tests work

- **The test decides when a reply arrives.** `api.hold()` plans an answer that is
  given later, so a loading state lasts as long as the test needs. There are no
  fixed waits. Playwright's clock replaces the 60-second timeout.
- **Elements are found as users find them:** by role, name and text.
- **`retries` is 0.** A test that fails sometimes is a finding. Do not add
  retries, longer waits or looser checks to make one pass.
- **Everything has a time limit:** 5 seconds for a check, 30 for a test, 10 minutes
  for the suite.
- **After a failure,** `test-results/` has a trace, a screenshot and the page's
  accessibility tree. Overflow checks name the elements that stick out.
- **Cleanup:** servers, browsers and the container stop after success, failure,
  Ctrl+C or SIGTERM. SIGKILL cannot be handled, and neither can a SIGTERM sent
  only to the outer `npx` or `npm` process. If a server is left over, the next run
  stops and names the port.
- **Fixtures** are placeholders, never guidance. `generated()` calculates citation
  positions, and the application's own parser checks the result.

## Integration suite

It needs the database from the [root README](../../README.md) with the evaluated
collection (`r07`), the cached embedding model, and `backend/.venv`. Set
`AFT_E2E_PYTHON` to use another Python. The server is
[`backend/tests/e2e_server.py`](../../backend/tests/e2e_server.py).

Two outcomes are **forced** there: a search without results, and no room for any
passage. The model's texts and errors are always simulated.

## What has been verified, and how

Checked on 30 December 2026.

| Subject                                 | How                                                                                             | Result                  |
| --------------------------------------- | ----------------------------------------------------------------------------------------------- | ----------------------- |
| Behavior in Chromium, Firefox, WebKit   | **Automated**, repeatable                                                                       | Passes                  |
| Touch, phone screens                    | **Emulated** in desktop browsers                                                                | Passes                  |
| 200% and 400% zoom                      | **Simulated** by windows with the same space (640 × 512, 320 × 256)                             | Passes                  |
| API answers, errors, timeout            | **Simulated** by the test                                                                       | Passes                  |
| API, database, retrieval                | **Real**, opt-in, with a mock model                                                             | Passes                  |
| Find-in-page opens technical details    | **Real browsers driven by a script**, once: Ctrl+F in Chrome 158, Firefox 162's own find        | The match stays in view |
| Screen reader                           | **Real screen reader driven by a script**, once: Orca 46.1 with Chrome 158, speech read as text | Works, see below        |
| Screen reader with a person listening   | **Not verified**                                                                                |                         |
| Safari, iPhone, iPad, Android phones    | **Not verified.** WebKit on Linux is related to Safari but is not Safari                        |                         |
| VoiceOver, NVDA, JAWS, TalkBack         | **Not verified**                                                                                |                         |
| Real input methods, on-screen keyboards | **Not verified**                                                                                |                         |
| Real Claude answers                     | **Not verified.** They cost money                                                               |                         |

### Orca

It spoke the landmarks and headings, "Waiting for a reply…", "Reply received" (as a
demonstration), a failed request, the error for an empty question, each reference
and source, "expanded" for technical details, and the reference on return from
**Back to answer**. The reply's text is not announced, by design.

It did not speak the names of the About region and the menu dialog when focus
moved into them, although its log shows that it received both. A person should
judge whether that matters.

### Find-in-page

Playwright cannot operate the browser's own find bar. In Chrome, find-in-page
opens details while the page is being rendered, which no script in the page can
imitate. The unit tests of `useFollowConversation` simulate that order of events.
After changing that hook, check by hand:

1. Ask a question whose reply has sources and scroll to the end.
2. Press Ctrl+F and search for `fingerprint`.
3. Technical details open, and the match must stay in view.

### Checklist for a person with a screen reader

1. Open the page. Are the page's purpose and "Unofficial" clear?
2. Ask a question. Are waiting and the reply announced once each?
3. Find the reply without help. Is it clear where it starts?
4. Open a source from a reference, read it, and use **Back to answer**. Do you know
   where you are after each step?
5. Send an empty question. Is the mistake clear?
6. On a narrow window, open the menu and choose About. Is the change clear?

## The About page failure in FE-004

**Unresolved: it could not be reproduced.** One check of content and sideways
scrolling together failed once, at 1440 × 900 on a first page load.

| Attempt                                                                         | First loads | Failures |
| ------------------------------------------------------------------------------- | ----------- | -------- |
| The original check on the FE-004 build, without load                            | 20          | 0        |
| The same with all processors busy                                               | 39          | 0        |
| Current build, separate tests, six window sizes: Chromium, with processors busy | 144         | 0        |
| The same in Firefox and WebKit, 48 each                                         | 96          | 0        |

Not every planned run finished. One further load of the original check, under load,
hit the script's own 20-second limit and gave no result. The Chromium batch of 200
was stopped by a time limit after 144, so 56 were never run. Neither counts as a
pass.

Its original record does not say which part failed, so the cause remains unknown,
and nothing was changed to fix it. `about.e2e.ts` now tests content and scrolling
separately, each on a first load, without waiting for a wrong result to change. If
it happens again, the failure will say what was wrong.

## Using the suite in CI (AFT-026)

Nothing is configured yet. A recipe:

1. Run in the image that `run-webkit.sh` names, pinned by digest. It has all three
   browsers and their libraries, so `playwright install` is not needed.
2. `npm ci`, then `npm run lint`, `npm run format:check`, `npm run test`.
3. `npx playwright test` runs all projects, including WebKit, and builds first.
4. Keep `playwright-report/` and `test-results/` as artifacts when it fails.
5. Stop a job with SIGINT, or with SIGTERM to the whole process group.
6. No secrets are needed. Do not give this job an Anthropic key.

Leave the integration suite out at first. It needs a database with the ingested
collection, and neither the publication nor the processed data is in this
repository. When upgrading Playwright, change `package.json` and the version and
digest in `run-webkit.sh` together; the script refuses to run if they differ.
