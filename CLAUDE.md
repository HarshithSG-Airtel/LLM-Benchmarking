# Notes for agents
- `/mnt/tmp` is ephemeral local SSD (wiped on VM reboot). Never put source, results, or the only copy of anything there; caches only.
- Commit and push results summaries (`results/`) and code regularly; see RECOVERY.md for what happened on 2026-12-05.
- Never write API keys into docs; reference `.env.local` (gitignored) instead.
