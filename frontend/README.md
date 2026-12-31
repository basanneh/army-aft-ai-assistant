# Army Fitness AI Assistant: Frontend

The browser client for the Army Fitness AI Assistant: a single-page React
application written in TypeScript, built with Vite and styled with Tailwind CSS.

**Current status (FE-006):** the chat sends each question to the backend API and
shows its answer. Each question is answered independently, without conversation
memory. Answers link to structured source details. There is no authentication,
persistence or streaming. The interface states that the application is
unofficial and limited to ATP 7-22.02.

> This is an independent project. It is not an official U.S. Army application and
> is not affiliated with or endorsed by the U.S. Army or the Department of Defense.

## Prerequisites

| Requirement | Version                                         |
| ----------- | ----------------------------------------------- |
| Node.js     | **24.23.0** (LTS), pinned in [`.nvmrc`](.nvmrc) |
| npm         | 11 (included with Node.js)                      |

`package.json` declares the Node.js versions every tool supports:
`^22.22.2 || ^24.15.0 || >=26.0.0`. [`.npmrc`](.npmrc) sets `engine-strict=true`,
so npm refuses to install with an unsupported Node.js version instead of failing
later.

### Installing Node.js with nvm (no sudo)

[nvm](https://github.com/nvm-sh/nvm) installs Node.js per user, in `~/.nvm`.

```bash
# Install nvm (official script; it adds three lines to ~/.bashrc)
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.41.0/install.sh | bash

# Open a new terminal (or load nvm now), then install the pinned version
export NVM_DIR="$HOME/.nvm" && . "$NVM_DIR/nvm.sh"
cd frontend
nvm install   # reads .nvmrc
```

### Activating Node.js in a new terminal

The nvm installer loads nvm in every new interactive terminal through
`~/.bashrc`, and `nvm install` makes 24.23.0 the default. Check with:

```bash
node --version   # v24.23.0
```

If `node` is not found, the shell did not read `~/.bashrc` (for example, a
non-interactive script). Load nvm explicitly:

```bash
export NVM_DIR="$HOME/.nvm" && . "$NVM_DIR/nvm.sh"
cd frontend && nvm use   # switches to the version in .nvmrc
```

## Installing dependencies

Run from `frontend/`:

```bash
npm ci
```

`npm ci` installs exactly the versions recorded in `package-lock.json` (the
equivalent of `uv sync --locked`). Commit `package-lock.json` whenever
dependencies change, and use `npm install <package>` only to add or upgrade one.

## Running with the API

The page calls `/api/v1/ask` on its own origin. In development, Vite forwards
`/api/` to FastAPI, so the browser never makes a cross-origin request and the API
needs no CORS settings.

1. Start the backend on port 8000. See "HTTP API" in the
   [root README](../README.md#http-api-aft-024).
2. Run `npm run dev` and open <http://localhost:5173>.

> **Every question costs money.** The backend calls the paid Claude API. It has no
> mock mode, and the frontend never falls back to simulated replies.

If the backend is not running, asking a question shows "The assistant could not
be reached". To use another address, set `AFT_API_PROXY_TARGET`
([Environment configuration](#environment-configuration)).

## Commands

All commands run from `frontend/`.

| Command                        | What it does                                                            |
| ------------------------------ | ----------------------------------------------------------------------- |
| `npm run dev`                  | Start the development server at <http://localhost:5173> with hot reload |
| `npm run build`                | Type-check, then build the production bundle into `dist/`               |
| `npm run preview`              | Serve the production build from `dist/` at <http://localhost:4173>      |
| `npm run lint`                 | ESLint, including type-aware rules                                      |
| `npm run format`               | Format all files with Prettier                                          |
| `npm run format:check`         | Check formatting without changing files (for CI)                        |
| `npm run typecheck`            | Type-check with the TypeScript compiler (no output files)               |
| `npm run test`                 | Run the tests once and exit (non-interactive, for CI)                   |
| `npm run test:watch`           | Run the tests in watch mode while developing                            |
| `npm run test:e2e`             | Browser tests in Chromium and Firefox ([details](e2e/README.md))        |
| `npm run test:e2e:webkit`      | Browser tests in WebKit, in Docker                                      |
| `npm run test:e2e:integration` | Browser tests with the local API and database, and a mock model         |

### Production build

```bash
npm run build     # writes dist/ (git-ignored)
npm run preview   # serves dist/ locally to check the production build
```

`dist/` is a static site (HTML, JavaScript and CSS). Vite's proxy is not part of
it, so production needs its own routing.

### Production routing requirements

[nginx.conf](nginx.conf) does this for local containers, without HTTPS; see
[Containers](../README.md#containers-aft-025). Nothing is deployed yet. A deployment
must:

- serve `dist/` and `/api/` from **one origin**, over HTTPS;
- forward `/api/` to FastAPI **with the path unchanged** (`/api/v1/ask`);
- leave `/api/` out of any rule that returns `index.html` for unknown paths.
  Otherwise the page gets HTML with status 200 and reports an unreadable response;
- wait **longer than 60 seconds** for a response, so that the proxy does not give
  up before the browser does;
- keep all credentials in the backend's environment.

> **Do not expose it publicly yet.** The API has no authentication and no limit per
> user, and every question costs money. Both must be solved first.

### Third-party license notices

Minification removes the license comments from bundled dependencies, so the
build writes them to a separate file instead:

```text
dist/.vite/license.md   # full license text of every dependency bundled into the JavaScript
```

It currently lists React, React DOM and Scheduler (all MIT). Vite's
`build.license` option in `vite.config.ts` generates it. Tailwind CSS keeps its
own `/*! tailwindcss … MIT License */` header at the top of the generated CSS
file.

> **Deployment requirement:** deploy or distribute these notices together with
> the bundle. That means `dist/.vite/license.md` and the CSS header. The license
> file is in a **hidden directory** (`.vite`), which some upload and sync tools
> skip by default. Check that your deployment includes it, or copy it to a
> visible path as part of the deployment step. The web image serves it as
> `/THIRD-PARTY-LICENSES.txt`.

The project's own code remains under the MIT License in the repository root.

## Testing

[Vitest](https://vitest.dev/) runs the tests in a simulated browser
([jsdom](https://github.com/jsdom/jsdom)), and
[React Testing Library](https://testing-library.com/docs/react-testing-library/intro/)
renders components and finds elements the way a user would: by role, label and
text, rather than by CSS classes.

- Tests live next to the code they test (`App.test.tsx` beside `App.tsx`).
- [`src/test/setup.ts`](src/test/setup.ts) adds DOM matchers such as
  `toBeInTheDocument()` and cleans up after each test.
- Tests import `describe`, `it`, `expect` and `vi` from `vitest` explicitly;
  there are no global test functions.
- Tests need no backend or network: `fetch` is replaced where it is used.
- `src/test/askResponses.ts` has one valid response for each RAG status. They are
  placeholders, not guidance. If the API's contract changes, change them, the
  types and the parser together: nothing generates them from the backend.
- jsdom does not calculate layout, and it has no modal dialogs or `matchMedia`.
  `setup.ts` adds minimal stand-ins, so these tests do **not** prove responsive
  layout, scrolling, focus trapping or Escape. The
  [browser tests](e2e/README.md) do.
- **The IME tests use simulated key events.** They check the code's rule for not
  sending while text is being composed. They are not verification in real Safari,
  with a real input method, or with a mobile keyboard.
- `src/test/deferredService.ts` is an answer service whose replies the test
  controls.

```bash
npm run test                          # all tests, once
npx vitest run src/App.test.tsx       # one file
npm run test:watch                    # re-run on change
```

### Browser tests

[Playwright](https://playwright.dev/) tests the production build in Chromium,
Firefox and WebKit. **[`e2e/README.md`](e2e/README.md)** describes the
prerequisites, the protection against paid calls, what is and is not verified, and
how to use the suite in CI.

```bash
npx playwright install chromium firefox   # once
npm run test:e2e
```

## Application layout

These FE-002 screenshots show the frame, from before chat was enabled.

| Desktop                                                                | Mobile                                                  | Mobile menu                                                                     |
| ---------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------------------------------------------------------------- |
| ![Desktop layout with sidebar](../docs/screenshots/fe-002-desktop.png) | ![Mobile layout](../docs/screenshots/fe-002-mobile.png) | ![Mobile layout with the menu open](../docs/screenshots/fe-002-mobile-menu.png) |

- **Shell:** `AppShell` provides the header, navigation, main area and
  disclaimer. From 1024 px (Tailwind's `lg`) the navigation is a sidebar; below
  that, `MobileNav` shows it in a drawer.
- **Drawer:** a native modal `<dialog>`. The browser moves focus into it, makes
  the page behind it inert, closes it on Escape and returns focus to the menu
  button.
- **Views:** [`src/navigation.ts`](src/navigation.ts) lists the destinations and
  reads the current one from the URL hash (`#/`, `#/about`), so links and the
  back button work without a router. Add a destination only when its view exists.
- **Focus:** changing view, by any route, first closes an open drawer and then
  moves focus to the view's `ScrollRegion`. The skip link goes there too.
  Closing the drawer without changing view returns focus to the menu button.
- **Scrolling:** each view renders one `ScrollRegion`, which scrolls inside the
  fixed frame. It must be the element that gets focus, because scrolling keys do
  not reach a scroll area inside the focused element. On windows shorter
  than 30rem (the `tall` variant in `src/index.css`), the whole page scrolls.
- **Scope:** [`src/publication.ts`](src/publication.ts) holds the publication
  named in the interface. Update it if the indexed source changes.

## Chat

| Desktop                                                                         | Mobile                                                                        | No complete answer                                                                               | API not reachable                                                                            |
| ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------- |
| ![Conversation on desktop](../docs/screenshots/fe-004-desktop-conversation.png) | ![Conversation on mobile](../docs/screenshots/fe-004-mobile-conversation.png) | ![Incomplete reply and a search without results](../docs/screenshots/fe-004-mobile-outcomes.png) | ![Failed request with a Try again button](../docs/screenshots/fe-004-mobile-unreachable.png) |

The replies above come from the real API and real retrieval, but from a mock
language model. That is why they are labelled as demonstrations.

- **State:** `useConversation` runs in `App`, above the views, so visiting About
  keeps the messages, the draft and a request in progress. Everything is in
  memory: a reload clears it.
- **Messages:** an assistant message is exactly one of `pending`, `complete`,
  `failed` or `cancelled`. Text is rendered as plain text, never as HTML or
  Markdown.
- **Answer service:** `App` takes an `AnswerService`
  ([`src/chat/answerService.ts`](src/chat/answerService.ts)). It receives one
  question and an `AbortSignal`, never earlier messages, because the API has no
  conversation memory. The default is `createApiAnswerService`.
- **One request at a time:** sending and retrying are both blocked while a
  request is pending. Retries happen only when the user presses **Try again**.
- **Cancellation:** unmounting or reloading the app aborts the request. That is not a failure,
  and a reply that still arrives is ignored. There is no cancel button.
- **Announcements:** `AppShell` holds the only status live region. It stays
  mounted in both views, so a reply that arrives while About is open is
  announced. It says what happened, never the reply's text. The line under the
  question box shows the same words but is not a live region. While the mobile
  menu is open the page behind it is inert, so the announcement waits and the
  latest one is made when the menu closes.
- **Scrolling:** `useFollowConversation` keeps the newest message in view unless
  the user scrolls away from it. Only scrolling counts as leaving: a question box,
  error message or window that changes size does not. Opening or closing technical
  details counts too, however it happens: the user is reading there. Browser
  find-in-page opens them without a click, so the hook watches the `open`
  attribute. In Chrome the resize observer then runs before the mutation
  observer, so it collects waiting changes itself. The user's own question
  always scrolls into view, from its start if it does not fit together with its
  placeholder. A reply too tall for the window also shows from its start.
- **Question box height:** CSS `field-sizing` where supported. `useAutoHeight`
  does the same in browsers without it, such as Firefox 128. The minimum and
  maximum heights are CSS in both cases.

**Demonstration service:** `createDemoAnswerService`
([`src/chat/demoAnswerService.ts`](src/chat/demoAnswerService.ts)) simulates
replies for working on the interface without a backend. The application never
uses it by itself, and it is not in the production bundle. Pass it to `App` to use
it. Only this service treats the question `/demo-error` as a request to fail; for
the API it is an ordinary question.

### API client

```text
useConversation → ApiAnswerService → askQuestion → fetch POST /api/v1/ask
                                          └→ parseAskResponse (validation)
```

- **Types** ([`src/api/types.ts`](src/api/types.ts)) mirror
  `backend/src/backend/api/schemas.py`, with the same field names.
- **Validation** ([`src/api/parse.ts`](src/api/parse.ts)): TypeScript types do not
  exist when the program runs, so every response is checked, as Pydantic does in
  the backend. First each field, then the rules between fields: for example,
  which fields each `rag_status` allows, and that every citation's offsets point
  at its own `[Source N]` marker. A response that breaks a rule is not shown.
  Unknown extra fields are ignored. Missing metadata stays `null`.
- A completed message keeps the whole validated `response`.

A successful request (HTTP 200) is not always an answer:

| `rag_status`               | Shown                                                                     | Try again       |
| -------------------------- | ------------------------------------------------------------------------- | --------------- |
| `generated`                | The answer                                                                | No              |
| `incomplete`               | The partial text and a notice that it stopped early                       | Only if no text |
| `empty_output`             | No answer was produced                                                    | Yes             |
| `insufficient_evidence`    | The search returned no passages; the publication may still have an answer | No              |
| `context_budget_exhausted` | A server limit prevented an answer; not the question's fault              | No              |

`insufficient_evidence` means only that retrieval returned nothing, which is rare.
If the model itself writes that the passages do not answer the question, the API
reports `generated`, and that text is shown like any other answer.

| Failure                                                | Shown                             | Try again |
| ------------------------------------------------------ | --------------------------------- | --------- |
| 422                                                    | Why the question was not accepted | No        |
| 500, and other statuses                                | A problem with the assistant      | Yes       |
| 502 `provider_error`                                   | Unusable language model response  | Yes       |
| 503                                                    | Busy, search or model unavailable | Yes       |
| 504, or no response within 60 seconds                  | Took too long                     | Yes       |
| Network failure, or a 5xx that is not the API's own    | Could not be reached              | Yes       |
| Malformed JSON, or a response that breaks the contract | A response that cannot be read    | Yes       |

- **After a 422** the question returns to the question box to be corrected. It
  replaces an empty or whitespace-only draft, but never a question the user has
  already begun, and it is not sent again until the user sends it.
- **Only the application's own messages are shown,** never the server's error text
  or an exception's. Answers are always plain text.
- **Nothing is retried automatically,** and a failure is never replaced by a
  simulated reply.

> **A timeout or cancellation does not stop the server.** It only stops this page
> from waiting. The backend may still finish the answer, and **the Claude call may
> still be charged**. Pressing **Try again** sends a new question, which can cost a
> second time.

### Question rules

[`src/chat/question.ts`](src/chat/question.ts) applies the API's documented rules
before sending: 1 to 1,000 characters, not blank, no NUL or broken Unicode. It
counts Unicode code points, as the API does, so an emoji such as 😀 is one
character. The question is sent unchanged. Only the server can check the API's
512-token limit, so that error arrives as a 422.

### Source references

| Desktop                                                                                      | Technical details                                                                | Mobile                                                                               | Source opened                                                             | Invalid references                                                                  |
| -------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| ![Answer with source references and cards](../docs/screenshots/fe-005-desktop-citations.png) | ![Technical details of a source](../docs/screenshots/fe-005-desktop-details.png) | ![Answer with references on mobile](../docs/screenshots/fe-005-mobile-citations.png) | ![A source card with focus](../docs/screenshots/fe-005-mobile-source.png) | ![Explanation of invalid references](../docs/screenshots/fe-005-mobile-invalid.png) |

The page and chapter details above are real metadata. The answers are placeholders
from a mock language model.

> **What a reference means.** A resolved reference names a passage that was given
> to the AI model. It does **not** show that the passage supports the statement, or
> that the statement is correct. Nothing in the interface may suggest otherwise.

| `citation_status`    | Shown                                                                                               |
| -------------------- | --------------------------------------------------------------------------------------------------- |
| `resolved`           | Each `[Source N]` is a button that opens its source card below the answer                           |
| `invalid_references` | The same for valid references. The others stay plain text, with a note saying why they lead nowhere |
| `missing_references` | "This reply does not reference any source." The model's own "I cannot answer" also has this status  |
| `not_applicable`     | No sources. An incomplete reply says that references in it were not checked                         |

- **Data:** [`src/chat/citations.ts`](src/chat/citations.ts) splits the answer and
  words the metadata. It only displays what the parser validated.
- **Offsets:** the API counts Unicode code points and JavaScript counts UTF-16
  units, so 😀 is one character there and two here. `stringIndexes` converts them.
- **Repeated references** share one card, which says how often it is referenced.
- **Scope:** Source 1 means something different in every answer. `CitedReply` keeps
  each reply's own elements, so a reference cannot open another reply's source.
- **Focus:** a reference is a button, not a link, because the URL hash selects the
  view. It moves focus to the card. **Back to answer** returns to the reference
  that was used last for that source, also after a visit to About, or to the first
  one if none was used. Both show an outline on any focus, not only after a key
  press, so that mouse and touch users can see where they are.
- **Missing metadata** is shown as "Not recorded". An empty page label counts as
  missing, and another page's label is never used instead.
- **Provenance:** `chunked-source` means that the stored text matched the processed
  file it was made from, not the PDF. The technical details say so.
- **Not available:** the API sends neither the passage text nor a link to the PDF.
- **Scrolling:** opening or closing technical details does not move the user. The
  unit tests simulate find-in-page. The real one was checked once, with Ctrl+F in
  Chrome 158 and Firefox 162's own find command
  ([details](e2e/README.md#find-in-page)). Safari was not checked.

## Environment configuration

Copy [`.env.example`](.env.example) to `.env.local` and adjust the values.
`.env.local` and every other `.env.*` file are git-ignored; only `.env.example`
is committed.

| Variable               | Purpose                                                                                                                          |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `AFT_API_PROXY_TARGET` | Where `npm run dev` and `npm run preview` forward `/api/`. Default `http://127.0.0.1:8000`. Never sent to the browser. Optional. |

The browser code reads no variables, and the frontend needs no credentials.

> **Warning: `VITE_` variables are public.** Vite embeds every `VITE_`-prefixed
> variable into the JavaScript bundle sent to the browser, where anyone can read
> it. Never put API keys, tokens, passwords or other secrets in them. Secrets
> belong on the backend only.

Vite reads `.env` files when the dev server starts or a build runs, so restart
`npm run dev` after changing them.

## Code quality

| Tool       | Configuration                                                                   | Role                 |
| ---------- | ------------------------------------------------------------------------------- | -------------------- |
| TypeScript | `tsconfig.json`, `tsconfig.app.json`, `tsconfig.node.json`, `tsconfig.e2e.json` | Strict type checking |
| ESLint     | `eslint.config.js`                                                              | Linting              |
| Prettier   | defaults; `.prettierignore`                                                     | Formatting           |

**TypeScript settings:**

- strict mode, plus `noUncheckedIndexedAccess`, `noUnusedLocals`,
  `noUnusedParameters`, `noFallthroughCasesInSwitch` and `verbatimModuleSyntax`;
- `tsconfig.app.json` covers `src/`, which runs in the browser and in tests;
- `tsconfig.node.json` covers `vite.config.ts`, which runs in Node.js;
- `tsconfig.e2e.json` covers the browser tests and Playwright's configuration;
- the compiler only type-checks; Vite does the actual compilation.

**ESLint rules:**

- the recommended JavaScript rules;
- `typescript-eslint`'s strict and stylistic **type-aware** rules, which include
  no `any`;
- the React Hooks rules;
- React Fast Refresh compatibility (`react-refresh`);
- `eslint-config-prettier` comes last and turns off the style rules that would
  conflict with Prettier.

**Coming from Python:**

| Python (backend)               | Frontend                       |
| ------------------------------ | ------------------------------ |
| `uv sync --locked` / `uv.lock` | `npm ci` / `package-lock.json` |
| Ruff (lint)                    | ESLint                         |
| Ruff (format)                  | Prettier                       |
| Type checker                   | `tsc` (`npm run typecheck`)    |
| Pytest                         | Vitest + React Testing Library |

## Styling

Tailwind CSS v4 is integrated through its official Vite plugin
(`@tailwindcss/vite`). There's no `tailwind.config.js` or PostCSS configuration:
[`src/index.css`](src/index.css) imports Tailwind and defines the theme in CSS.

The palette:

- **Olive green** brand colors, `brand-50` to `brand-950`. They're named `brand`
  because Tailwind 4.3 already has a built-in `olive` palette, which is
  near-grey;
- Tailwind's built-in **neutral** greys;
- **white**.

Text and background colors meet WCAG AA contrast.

Tailwind v4 targets modern browsers (Safari 16.4+, Chrome 111+, Firefox 128+).

## Directory structure

```text
frontend/
├── index.html              # HTML entry point loaded by Vite
├── package.json            # Scripts, Node.js engines and dependencies
├── package-lock.json       # Exact dependency versions (commit it)
├── .nvmrc                  # Node.js version for nvm (24.23.0)
├── .npmrc                  # engine-strict=true (no credentials here)
├── .env.example            # Documented environment variables (placeholders)
├── .prettierignore         # Files Prettier skips
├── eslint.config.js        # ESLint flat configuration
├── tsconfig.json           # References the three configurations below
├── tsconfig.app.json       # Strict TypeScript for src/ (browser and tests)
├── tsconfig.node.json      # Strict TypeScript for vite.config.ts (Node.js)
├── tsconfig.e2e.json       # Strict TypeScript for the browser tests
├── vite.config.ts          # Vite plugins, API proxy and Vitest settings
├── playwright.config.ts    # Browser tests with planned API answers
├── playwright.integration.config.ts  # Opt-in: real API, mock model
├── e2e/                    # Browser tests (see e2e/README.md)
└── src/
    ├── main.tsx            # Mounts <App /> into #root
    ├── App.tsx             # Chooses the view and sets the page title
    ├── navigation.ts       # Destinations and the current view (URL hash)
    ├── publication.ts      # The publication named in the interface
    ├── index.css           # Tailwind import, brand colors, focus styles
    ├── api/                # API types, response validation, client
    ├── chat/               # Messages, state, outcomes, answer services
    ├── views/              # AssistantView, AboutView
    ├── components/
    │   ├── layout/         # AppShell, AppHeader, Sidebar, MobileNav, ...
    │   └── conversation/   # ConversationLayout, MessageList, Composer, ...
    └── test/
        └── setup.ts        # Test setup (DOM matchers, cleanup, stand-ins)
```

Generated and ignored: `node_modules/`, `dist/`, `coverage/`, `test-results/`,
`playwright-report/` and `*.tsbuildinfo`.

> **Avoid a directory named `lib`.** The repository's `.gitignore` still contains
> the Python template rule `lib/`, which ignores **any** directory named `lib`,
> including `frontend/src/lib/`. Files there would silently never be committed.
> Use another name (for example `src/utils/`), or narrow the rule first.

## Not verified yet

Safari, real phones and tablets, a person using a screen reader, and screen readers
other than Orca have not been tried. The one failure of the About page check in
FE-004 could not be reproduced and is unresolved. Details are in
[`e2e/README.md`](e2e/README.md#what-has-been-verified-and-how).

## Known limitations

- **TypeScript is pinned to 6.0.x.** TypeScript 7 is available, but
  `typescript-eslint` 8 supports only TypeScript below 6.1. Upgrade when
  `typescript-eslint` supports TypeScript 7.
- **Real Claude answers have not been tried in the interface.** FE-004 was checked
  with the real API and retrieval but a mock language model.
- **`npm audit` reports two moderate vulnerabilities** (30 December 2026) in
  `minimatch` and `@isaacs/nonrecursive-glob-match`, which only development tools
  use. Neither is in the production bundle. Updating them is separate work.
- **The contract is copied by hand.** A backend change that breaks it shows up as
  an unreadable response, not as a build error.
- **No favicon:** deliberately empty, since the project uses no logos or insignia.
