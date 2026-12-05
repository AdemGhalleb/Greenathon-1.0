# AquaLens — instructions for coding agents

This repo is worked on by 3 team members (A, B, C) on separate machines. Each drives their own coding agent(s). Git + `TEAM_TASKS.md` are the only coordination channel.

**If you don't know which member you work for, ask the user: "Are you working as member A, B or C?"**

## Every session
1. `git pull --rebase`.
2. Read `TEAM_TASKS.md` §0 (protocol), §2 (folder ownership), §3 (frozen contracts), then your member's section.
3. Read the last entries of `progress/<member>.md` and `git log --oneline -15`.
4. Run your member's **smoke check** (top of your section). If it fails, fixing it is your first task.
5. Claim the first eligible task: mark it `🔄 claimed <member>/<agent> <HH:MM>`, commit `<ID>: claim`, push. If your push or rebase conflicts on that line, pick another task.

## While working
- Only modify files in your member's folders. Code against the contracts in §3; use the listed mocks for anything not delivered yet. Never edit another member's code. Contract problems go in §8.
- Commit small and often. Messages start with the task id (`B-07: ...`). `git pull --rebase` before every push. Never force-push. Never commit data, weights, `.env*` or secrets.
- Stop and ask your human before:
  - changing a contract
  - touching files outside your folders
  - deleting or overwriting data or artifacts
  - editing the test split
  - tagging a freeze
  - uploading a P4 submission
  - anything involving credentials

## Finishing a task
- Run the task's "Done when" check yourself. Tick `[x]` only if it passes, with evidence: ` — ✅ <command → result> (<commit>)`. Never weaken a check or edit the task text to make it pass. If you can't finish, mark it `🟡` or `⛔ see §8`.
- Append a session entry to `progress/<member>.md` (Done / Evidence / Next / Gotchas).
- If another member consumes what you delivered, add a §9 Handoff log entry (what, contract, verify command, limits, next) and tell your human to notify them.
- Leave `main` in a state where your smoke check passes.

## Project skills (`.claude/skills/`)
Use them; they encode the agreed procedures:
- `task-board`: every session (claim, tick, handoff, blocker)
- A: `train-experiment`, `coco-submission`
- B: `esp32-deploy`, `p5-measure`, `train-experiment`
- C: `gazebo-sim`, `n8n-agent`
- Everyone: `report-section`

Strategy: `AquaLens_Plan_GREENATHON_SmallTrash-Net.pdf` (rev. 3). Target hardware: ESP32-WROOM-32S (520 KB SRAM, no PSRAM, 4 MB flash).
