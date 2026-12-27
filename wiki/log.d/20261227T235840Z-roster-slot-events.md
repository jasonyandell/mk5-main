
## [2026-12-27 | 3380ca51 | Wait for cpu-slot admission and check the pinned headless shell]

**Updated:** #267 on top of 3380ca51. The tests hold temporary slots until explicit release and observe registration before opening capacity. The e2e check asks the installed Playwright CLI for its headless shell after node setup and reports UNAVAILABLE if that build lacks its installation marker.
