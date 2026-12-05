---
name: task-board
description: Claim, finish, hand off or report a blocker on an AquaLens team task in TEAM_TASKS.md. Use at the start of every work session, when picking the next task, when a task is done, when delivering something another member consumes, or when blocked. Triggers - "next task", "claim A-07", "I'm done", "tick", "handoff", "blocked", "start session".
---

# AquaLens task board protocol

The board is `TEAM_TASKS.md`. Its §0 is the full protocol; this skill is the step-by-step version. Always know which member (A, B or C) you work for. If you don't, ask.

## Start a session
1. `git pull --rebase`
2. Read `TEAM_TASKS.md` §0, §2, §3 and your member's section. Read the last 2–3 entries of `progress/<member>.md`. Run `git log --oneline -15`.
3. Run your member's **smoke check** (top of your section). If it fails, repairing it is the task. Don't start anything new.

## Claim a task
1. Pick the **first** unticked task in your section that has no `🔄` and whose dependencies are ✅ or mocked in §3.
2. Edit **only that line**: append ` — 🔄 claimed <member>/<agent> <HH:MM>`.
3. `git add TEAM_TASKS.md && git commit -m "<ID>: claim" && git pull --rebase && git push`.
4. If the rebase conflicts on that line, someone else claimed it first. Run `git rebase --abort && git reset --hard origin/main`, but only if you have no other uncommitted work. Then pick another task.

## Finish a task
1. Run the task's **"Done when"** check yourself. Copy the key output.
2. If it passes, replace the 🔄 note with ` — ✅ <command → key result> (<short commit hash>)` and change `- [ ]` to `- [x]`.
   - If it only partly passes: ` — 🟡 <what is missing>` and leave `[ ]`.
   - Never edit the task text or its "Done when", and never weaken a test to get a pass.
3. Append to `progress/<member>.md`:
   ```
   ## <YYYY-MM-DD HH:MM> <member>/<agent> — <ID>
   Done: ...
   Evidence: <command → result>
   Next: ...
   Gotchas: ...
   ```
4. Commit (`<ID>: done`), pull with rebase, push. The smoke check must still pass.

## Hand off (when another member consumes your output; see §7 of the board)
Append one line to §9 Handoff log:
`- <HH:MM> <FROM> → <TO> · <what> (<path / tag / commit>) · contract <C1–C6> · verify: <one command> · limits: <known issues> · next: <who does what>`
Then tell your human to notify the receiving member directly.

## Blocked or a contract problem
Append to §8: `- [ ] <date HH:MM> <member> → <member>: <problem> — proposed fix`. Mark your task ` — ⛔ see §8`. Continue with the next eligible task, using the mock. **Never** edit another member's files or a §3 contract on your own.

## Stop and ask your human before
- changing a contract
- touching files outside your folders
- deleting or overwriting data or artifacts
- touching the test split
- tagging `fw-final` or `final`
- uploading a P4 submission
- anything involving credentials
