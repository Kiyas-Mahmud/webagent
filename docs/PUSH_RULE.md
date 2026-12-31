# "Push koro" rule (both lab PCs)

User decision, 2026-12-31. Kiyas often works from the office and solves problems from GitHub alone. **What is not pushed, Kiyas cannot see.**
When Kiyas or a teammate says "push koro", "report push koro" or "log push koro", push **everything** below. This is the standing
permission for these pushes; do not ask again.

1. **Report:** `RUN=<run> scripts/lab.sh report` for each run worked on that day (v4 tests: `scripts/v4_dev.sh report` when the run is finished).
2. **Note:** write a short note in a temporary file: what was done today, what is running, every problem with its error text, what was tried,
   what was decided, what is open. Simple words; Banglish is fine.
3. **Logs:** `python3 scripts/push_logs.py --note NOTE.md`. All runs with their episodes, model inputs and outputs, run log, memory, PC state.
   Safe while a run is going. A run whose name starts with `pilot`, `retired` or `dev-` must be named: `... push_logs.py --note NOTE.md RUN`.
4. **Code:** `git status` in every work folder. Update `project_progress.md`, commit your own finished changes on the current branch, push it.
   Push commits that are not on GitHub yet. Unfinished work goes to a new branch `backup/<pc>-<date>`, never into the main work branch.
5. **Say what was pushed:** branch names and the number of episodes. Only if the output says "Pushed to GitHub" / "Logs pushed to GitHub".
   Otherwise say that the push failed, with the error.

Limits:
- Never force-push, delete a branch, a log or a run folder. Never push passwords, keys or tokens (the script stops when it finds one).
- While a run is going: no `git pull`, no branch change and no edit of the files in `sources` of its `plan.json`. A fix goes to its own
  branch and is used by a **new** run with a new name.
- Changes you did not make: do not throw them away and do not commit them silently; name them in the note.
- Screenshots stay on the PC. If one is needed, Kiyas asks for that episode by name.

## Reading the logs somewhere else

```bash
git fetch origin results/live-<run>
```

`logs/STATUS.md` first, then `logs/notes/`, then unpack `logs/episodes/*.tar.xz` and `logs/latest.tar.xz`.
