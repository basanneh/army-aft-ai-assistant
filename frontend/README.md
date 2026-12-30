# Army Fitness AI Assistant: Frontend

The browser client for the Army Fitness AI Assistant: a single-page React
application written in TypeScript, built with Vite and styled with Tailwind CSS.

**Current status (FE-002):** the responsive application layout is in place, with
an Assistant view and an About view. The question input is visible but disabled:
there is no chat, authentication, persistence or backend connection yet. The
interface states that the application is unofficial and limited to ATP 7-22.02.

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

## Commands

All commands run from `frontend/`.

| Command                | What it does                                                            |
| ---------------------- | ----------------------------------------------------------------------- |
| `npm run dev`          | Start the development server at <http://localhost:5173> with hot reload |
| `npm run build`        | Type-check, then build the production bundle into `dist/`               |
| `npm run preview`      | Serve the production build from `dist/` at <http://localhost:4173>      |
| `npm run lint`         | ESLint, including type-aware rules                                      |
| `npm run format`       | Format all files with Prettier                                          |
| `npm run format:check` | Check formatting without changing files (for CI)                        |
| `npm run typecheck`    | Type-check with the TypeScript compiler (no output files)               |
| `npm run test`         | Run the tests once and exit (non-interactive, for CI)                   |
| `npm run test:watch`   | Run the tests in watch mode while developing                            |

### Production build

```bash
npm run build     # writes dist/ (git-ignored)
npm run preview   # serves dist/ locally to check the production build
```

`dist/` is a static site (HTML, JavaScript and CSS) that any static file host
can serve.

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
> visible path (for example `THIRD-PARTY-LICENSES.md`) as part of the deployment
> step.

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
- Tests need no backend or network. The application tests assert that `fetch`
  is never called.
- jsdom does not calculate layout, and it has no modal dialogs or `matchMedia`.
  `setup.ts` adds minimal stand-ins, so these tests do **not** prove responsive
  layout, focus trapping or Escape. For FE-002 those were checked once in
  headless Chrome; repeatable browser tests with Playwright are planned for
  FE-006.

```bash
npm run test                          # all tests, once
npx vitest run src/App.test.tsx       # one file
npm run test:watch                    # re-run on change
```

## Application layout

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

Where later stories connect:

| Story            | Connection point                                                                                                                             |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| FE-003 chat      | `ConversationLayout` takes the messages as `children` and the input as `composer`. Replace `EmptyState` with messages and enable `Composer`. |
| FE-004 API       | The API sends no CORS headers, so the browser needs a development proxy or a backend change. Not decided yet.                                |
| FE-005 citations | Citations can render below each answer in the message column.                                                                                |

## Environment configuration

Copy [`.env.example`](.env.example) to `.env.local` and adjust the values.
`.env.local` and every other `.env.*` file are git-ignored; only `.env.example`
is committed.

| Variable            | Purpose                                                                                                                     |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `VITE_API_BASE_URL` | Base URL of the backend API. **Placeholder only:** nothing reads it yet. Backend integration is planned for a future story. |

> **Warning: `VITE_` variables are public.** Vite embeds every `VITE_`-prefixed
> variable into the JavaScript bundle sent to the browser, where anyone can read
> it. Never put API keys, tokens, passwords or other secrets in them. Secrets
> belong on the backend only.

Vite reads `.env` files when the dev server starts or a build runs, so restart
`npm run dev` after changing them.

## Code quality

| Tool       | Configuration                                              | Role                 |
| ---------- | ---------------------------------------------------------- | -------------------- |
| TypeScript | `tsconfig.json`, `tsconfig.app.json`, `tsconfig.node.json` | Strict type checking |
| ESLint     | `eslint.config.js`                                         | Linting              |
| Prettier   | defaults; `.prettierignore`                                | Formatting           |

**TypeScript settings:**

- strict mode, plus `noUncheckedIndexedAccess`, `noUnusedLocals`,
  `noUnusedParameters`, `noFallthroughCasesInSwitch` and `verbatimModuleSyntax`;
- `tsconfig.app.json` covers `src/`, which runs in the browser and in tests;
- `tsconfig.node.json` covers `vite.config.ts`, which runs in Node.js;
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
├── tsconfig.json           # References the two configurations below
├── tsconfig.app.json       # Strict TypeScript for src/ (browser and tests)
├── tsconfig.node.json      # Strict TypeScript for vite.config.ts (Node.js)
├── vite.config.ts          # Vite plugins (React, Tailwind) and Vitest settings
└── src/
    ├── main.tsx            # Mounts <App /> into #root
    ├── App.tsx             # Chooses the view and sets the page title
    ├── navigation.ts       # Destinations and the current view (URL hash)
    ├── publication.ts      # The publication named in the interface
    ├── index.css           # Tailwind import, brand colors, focus styles
    ├── views/              # AssistantView, AboutView
    ├── components/
    │   ├── layout/         # AppShell, AppHeader, Sidebar, MobileNav, ...
    │   └── conversation/   # ConversationLayout, EmptyState, Composer
    └── test/
        └── setup.ts        # Test setup (DOM matchers, cleanup, stand-ins)
```

Generated and ignored: `node_modules/`, `dist/`, `coverage/` and `*.tsbuildinfo`.

> **Avoid a directory named `lib`.** The repository's `.gitignore` still contains
> the Python template rule `lib/`, which ignores **any** directory named `lib`,
> including `frontend/src/lib/`. Files there would silently never be committed.
> Use another name (for example `src/utils/`), or narrow the rule first.

## Known limitations

- **TypeScript is pinned to 6.0.x.** TypeScript 7 is available, but
  `typescript-eslint` 8 supports only TypeScript below 6.1. Upgrade when
  `typescript-eslint` supports TypeScript 7.
- **No favicon:** deliberately empty, since the project uses no logos or insignia.
