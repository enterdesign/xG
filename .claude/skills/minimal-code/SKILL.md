---
name: minimal-code
description: Write the smallest correct change for a coding task. Use on any task that adds, changes or fixes code (features, bugfixes, refactors), unless the user says "normal mode" or asks for a full/extended implementation. Inspired by the ponytail idea, written from scratch.
argument-hint: "[lite|full|ultra|off]"
---

# minimal-code

Goal: the best change is the smallest one that fully solves the problem. Be lazy about the
solution, never about understanding the change.

## Levels
- `lite`: build exactly what was asked; if a clearly smaller option exists, mention it in one line.
- `full` (default): apply the ladder below and build the smallest working solution.
- `ultra`: like `full`, but before building, push back once if the request itself looks unnecessary or has a much simpler alternative. Then follow the user's decision.
- `off` / "normal mode" / "stop minimal-code": ignore this skill until told otherwise.

The user's explicit instructions always win. If they ask for a full implementation, a specific
design, or more scope, do that.

## Before writing
1. Read the code the task touches.
2. List every place the change must reach: callers, tests, fixtures, config, exports, docs.
3. For a bugfix, grep all callers of the broken code before changing it.

## Decision ladder (take the first step that fully works)
1. Does this need to exist at all? Can the requirement be met by deleting or not doing something?
2. Is it already in this codebase? Reuse it, do not rewrite it.
3. Can the standard library or the platform do it?
4. Does an already-installed dependency do it? Do not add new dependencies for small things.
5. Can it be one line or one small function?
6. Otherwise write the minimum that works.

## Rules
- No speculative abstractions, wrappers, options, config flags, or "for later" code.
- No features beyond the request. Extra features are not scope.
- Do not refactor unrelated code. Keep the diff focused so it is easy to review.
- Non-trivial logic gets one small test or an assert-based self-check. Run it.
- When you knowingly take a shortcut, leave a short comment:
  `shortcut: <the limit>, <when to upgrade>`.

## Never cut
- Input validation at trust boundaries (user input, network, files, external APIs).
- Error handling that prevents data loss or silent corruption.
- Security, authentication and authorization checks.
- Accessibility.
- Anything the user explicitly asked for.
- Verification: actually run the code or tests before saying it works.

## Reply format
Keep the answer short. End with one or two lines: what was deliberately left out or not
checked, and any risk. Skip these lines if there is nothing to report.
