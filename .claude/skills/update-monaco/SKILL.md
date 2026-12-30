---
name: update-monaco
description: How to update monaco-editor or monaco-vim in Compiler Explorer and check nothing broke. Use when bumping either package, reviewing a dependency PR that does, or changing which Monaco features or languages are bundled.
---

# Updating Monaco

Monaco is 0.x, so minor releases break things. Passing unit tests say little: they run under happy-dom, which renders
nothing.

1. Read Monaco's changelog for every version between the current one and the target.
2. Bump the package, then check each place that depends on Monaco's layout or internals:
   - the feature and language imports in `static/monaco-setup.ts`. A missing one removes a feature without any error
   - the aliases and worker entries in `webpack.config.esm.ts`
   - the declarations in `static/client.d.ts`, and that `monaco.*` types haven't silently become `any`
   - uses of private Monaco members in `static/`. Check that each one still exists in the new version's source
   - the monaco-vim workarounds. Remove any whose linked upstream issue is fixed
3. Run `npm run ts-check`, `npm run lint`, the unit tests and a production `npm run webpack`.
4. Run the whole Cypress suite (`docs/UsingCypress.md`). After every test, `cypress/support/css-variables.ts` fails it if a
   rendered element uses a theme colour variable that hasn't reached it. That happens when Monaco moves a popup outside
   `.monaco-editor`.
5. Try these in a browser, ideally Firefox and Safari as well as Chrome:
   - autocomplete, hover, parameter hints, rename and go to symbol, in C++ and TypeScript
   - vim mode, including `>>` and Replace mode
   - context menus in the source and compiler panes
   - syntax highlighting for languages built on Monaco's own grammars
   - every theme, in the editor and the diff view, and print preview
   - find, folding and copy/paste
6. In the PR, list what you tried by hand and in which browsers, and what still needs a person to test.
