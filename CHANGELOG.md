# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-25

### Changed

- Text returned alongside tool calls is now scanned.
- **Behaviour change:** when retries are exhausted with the default
  `on_exhausted="return"`, a tool call whose arguments still contain a
  placeholder now raises `PlaceholderLeakError` instead of executing.
- Retry nudges are tagged with `additional_kwargs["retry_reminder"] = True`.
- README: `ModelCallLimitMiddleware` does not count retries made inside
  `wrap_model_call`; recommend `check_tool_args` for outbound tools.

## [0.1.0] - 2026-10-25

### Added

- `PlaceholderGuardMiddleware`: detects unfilled placeholders and forbidden terms
  in final text and tool arguments, with `retry`, `block` and `flag` strategies.
- `find_placeholders`, `Finding`, `PlaceholderLeakError`,
  `DEFAULT_PLACEHOLDER_PATTERNS`, `OPTIONAL_PATTERNS`.
