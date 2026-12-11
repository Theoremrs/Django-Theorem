"""Owner-authorized live/GPU research qualification harnesses (HG-R01..HG-R06).

These suites distinguish runtime integration from empirical neural gain. Each test
requires explicit operator opt-in environment variables (`THEOREM_RUN_HUGINN_LIVE=1`,
`THEOREM_RUN_HUGINN_LORA=1`, `THEOREM_RUN_RESEARCH_STUDY=1`) and authorized GPU/compute;
when absent, each gate skips honestly with a named blocker rather than mocking a pass.
"""
