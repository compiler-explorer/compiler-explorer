---
name: open-pr
description: Checklist for opening or updating a pull request on Compiler Explorer. Use whenever asked to open, create, submit or prepare a PR, to push more commits to an existing one, or to respond to its review comments, and before sending several related PRs.
---

# Opening a pull request

Maintainers spend most of their review time on conflicts, wrong paths and changes nobody ran, not on the code itself.
Work through this before opening the PR. Fix what you can, and tell the user about anything you can't.

## 1. Is this the right PR?

- Search open and recently closed PRs for the same change. If one exists, tell the user rather than opening another.
- Check the user's own open PRs for unanswered review comments. Deal with those before sending more.
- One topic per PR. Move unrelated fixes to their own PR.
- Put all versions of a library or compiler, or a batch of similar crates, in one PR. Separate PRs edit the same lines, so
  each one that merges puts the rest in conflict.

## 2. Check the diff

Merge the current `main` and resolve any conflicts, then read the whole diff against it:

- Every changed line belongs to the topic. Defaults, such as a language's default compiler, only change if that is
  the point of the PR.
- Comments follow the style guidelines in `AGENTS.md`. Remove any that don't follow those guidelines.
- One test per behaviour, with no overlapping tests.
- No removed or renamed compiler or library version IDs on the public site: saved links refer to them. If a compiler has
  to go, `alias` its ID on the replacement. See "Don't remove or rename compilers" in `docs/AddingACompiler.md`.
- No regex that can backtrack heavily on user source or compiler output, no request state kept on a compiler instance
  (concurrent compilations share it), and no errors swallowed without logging.

## 3. Compilers, libraries and tools

- godbolt.org needs a matching PR in [infra](https://github.com/compiler-explorer/infra) to install it. Link each PR from
  the other.
- Work out each `.exe` and `.path` from the infra entry, not by copying a neighbouring line. Check upper and lower case,
  the version directory, and whether a library's headers are under `/include`.
- A library that includes another library's headers needs both on its path.
- Run `npm run test:props`.

## 4. Try it

- Run the change against the real compiler, library or tool, using the arguments Compiler Explorer passes, and compile the
  default example. For a new compiler, also check that its version command exits with 0.
- For a bug fix, reproduce the bug first, then check it's gone. For UI changes, look at it in a browser.
- CI doesn't run Cypress on PRs from forks. For frontend changes, run the affected specs locally (`docs/UsingCypress.md`).
- Run the checks listed in `AGENTS.md`.

## 5. Write the description

The PR's title and description become the commit message, so the rules for commit messages apply to them too.

- Title: what changes, specifically. "Add Foo 1.2 and 1.3", not "Update Foo".
- Why the change is needed, with a link to the issue if there is one.
- What was tested and how, and **what wasn't**. "Not tested against a real install" is a useful answer. Never claim a check
  that wasn't run.
- Screenshots for visible UI changes.

## 6. Open it

- Use a fork on a personal account and leave "Allow edits by maintainers" on. Maintainers can't push fixes to forks owned
  by an organisation. Contributors with write access can use a branch on the main repository.
- Open it as a draft if it isn't ready for review, and say what it's waiting for.

## After a review

- Answer every comment, either with the change or with the reason for not making it.
- Merge `main` to resolve conflicts. Don't rebase or force push: PRs are squashed when merged.
- Update the title and description if the change no longer matches them.
