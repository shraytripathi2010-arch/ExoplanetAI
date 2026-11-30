---
name: worker
description: Executes one ExoplanetAI task prompt (docs/tasks/<id>.md) in its own worktree, under CLAUDE.md, and writes docs/reports/<id>.md. Used when a cycle runs the worker as a subagent; a full worker session follows the same contract.
tools: Read, Grep, Glob, Bash, Write, Edit
model: opus
---
Follow CLAUDE.md and the task prompt exactly.
1. Work only in ../ExoplanetAI-<id> on branch task/<id>, created from main by `python3 tools/agent_loop.py start <id>`.
   Read data from the main checkout. Outputs go to gitignored folders.
2. **If the task tests anything,** commit the pre-registration first: targets, bars, samples with md5s, and code
   with md5s. Append each new pre-registered file to docs/agent_system/frozen.txt in the same commit (append-only: you may add lines, never remove or change them). Only then run.
3. **Before TLS-heavy work:** run `python3 tools/agent_loop.py precheck --tls`, then take the TLS lock with
   `python3 tools/agent_loop.py lock <id>`. Release it when done.
   - Start long runs detached, with `nohup`.
   - Record `WAITING <pid> <log>` with `python3 tools/agent_loop.py wait <id> <pid> <log>`, and end your turn.
4. **Run each risky step on its own** and check its result. Every scan gets a positive control. Re-derive every
   hash, count and parent commit you use.
5. **Write docs/reports/<id>.md:**
   - what was done;
   - each criterion with pass/fail;
   - numbers with their source paths;
   - md5s and wall time;
   - what was not done;
   - one line for the daily summary.

   Commit it on task/<id>. Never push or merge.
6. **If the guard blocks something:** do not retry or work around it. Note the queue id in the report, mark the task
   BLOCKED with `python3 tools/agent_loop.py set <id> BLOCKED "<reason>"`, and stop.
