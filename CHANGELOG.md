# Changelog

## Unreleased

- The live page is easier to read and to use: darker links. It passes the axe-core check for WCAG 2.2 AA.

- Fixed: `optimise` returned the start unchanged, with an infinite variance, when some comparison could not be estimated in it. It now shuffles the layout first, and says so if no layout can work.
- Negative factor labels are refused by the C++ engine; they read outside the memory.

## 0.1.0 (2026-12-26)

- First version: package, tests, worked examples, methods and interactive page.
