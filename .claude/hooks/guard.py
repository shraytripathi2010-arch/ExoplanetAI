#!/usr/bin/env python3
"""PreToolUse guard for ExoplanetAI agent sessions (registered in .claude/settings.json).

Reads the hook payload on stdin and either allows the call (exit 0, no output) or denies it with a reason.
Approvable actions are also appended to docs/approvals_pending.md (tools/approvals_queue.py). Some actions are
refused outright and never queued: force-push, rewriting pushed history, chained destructive commands, unscoped
staging, and edits to the guardrails themselves.

Rules (ids appear in the queue and in docs/agent_system/guard_tests.md):
  push               git push                                               queue
  force-push         git push --force / -f / --force-with-lease / +ref      outright
  merge-into-main    merge, rebase, cherry-pick, pull, reset, revert, am or commit with main checked out;
                     update-ref / branch -f / push . onto main              queue
  rewrite-pushed     rebase, reset <commit>, commit --amend, filter-branch/-repo when HEAD is already on a
                     remote branch                                          outright
  chained-destructive  a destructive or history-rewriting step chained with other steps (&&, ||, ;, newline)
                                                                            outright
  delete             rm/rmdir/unlink/shred/find -delete/xargs rm outside scratch roots; git clean, git rm,
                     worktree remove/prune, branch -d/-D, stash drop/clear, reset --hard, checkout -- / restore;
                     inline Python deleting non-scratch paths               queue
  protected-write    writes to training.csv, best_model.joblib, best_model_metadata.json or the live DBs, by
                     Edit/Write, shell or Python (inline, or a script whose own lines write them)    queue
  promotion          anything written under models/; running retrain_pipeline's tick/retrain/append, tools/approve.py,
                     chflags; POSTs to the app                              queue
  restart            launchctl; kill/pkill/killall of the app; starting web/app.py or flask        queue
  prereg-edit        RESULTS_SUMMARY.md changed other than by pure insertion; files in docs/agent_system/frozen.txt (that list is itself append-only)
                     edited                                                 queue
  guard-files        edits to CLAUDE.md, .claude/, .git/hooks/, tools/githooks/, tools/approve.py,
                     tools/approvals_queue.py, docs/approvals_pending.md    outright
  stage-all          git add -A/--all/./-u, git commit -a                   outright
  stage-forced       git add -f / --force                                   outright
  commit-protected   staging or committing training.csv, models/*.joblib, audit/ or data/          queue
                     (audit/ is never committable: outright)
  commit-content     absolute local paths or secrets in a staged diff or commit message            outright
  unparseable        a command the guard cannot parse that touches a guarded operation            outright
Failing closed: any internal error denies the call and is logged to .agent/guard_errors.log.
"""
import json
import os
import re
import shlex
import subprocess
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools"))
import approvals_queue as aq  # noqa: E402

PROTECTED_NAMES = ("training.csv", "best_model.joblib", "best_model_metadata.json", "exoplanet_candidates.db", "exoplanet.db")
REGISTER = "RESULTS_SUMMARY.md"
FROZEN_LIST = "docs/agent_system/frozen.txt"   # append-only for agents, like the register: they may freeze, never unfreeze
GUARD_PATTERNS = ("CLAUDE.md", ".claude/", ".claude\\", ".git/hooks", "tools/githooks", "approve.py", "approvals_queue.py",
                  "approvals_pending.md")
SCRATCH = re.compile(r"^(/private)?/tmp/claude-|^(/private)?/var/folders/.*/claude-|/\.agent/scratch(/|$)|/data/(.+/)?tmp(/|$)|/data/(.+/)?scratch(/|$)")
WRAPPERS = {"nice", "nohup", "time", "env", "command", "exec", "caffeinate", "sudo", "timeout", "stdbuf",
            "builtin", "setsid", "arch", "xcrun"}
READ_PROGS = {"cat", "head", "tail", "less", "more", "wc", "md5", "md5sum", "shasum", "sha256sum", "ls", "stat", "file", "grep",
              "egrep", "fgrep", "rg", "diff", "cmp", "du", "cut", "sort", "uniq", "xxd", "hexdump", "echo", "printf", "test", "[",
              "awk", "sed", "jq", "column", "realpath", "dirname", "basename", "find", "tr", "comm", "join", "paste", "nl", "od", "for", "case", "select",
              "done", "fi", "esac", "in", "read", "local", "export", "open"}
GIT_READ = {"log", "show", "diff", "status", "ls-files", "rev-parse", "check-ignore", "blame", "cat-file", "branch", "worktree",
            "remote", "config", "for-each-ref", "merge-base", "rev-list", "describe", "shortlog", "grep", "fetch", "tag", "stash"}
DESTRUCTIVE_GIT = {"reset", "rebase", "cherry-pick", "merge", "revert", "filter-branch", "filter-repo", "update-ref", "push", "clean",
                   "rm", "restore", "pull", "am"}
DELETE_PROGS = {"rm", "rmdir", "unlink", "shred", "srm", "trash"}
PY = re.compile(r"^python(\d(\.\d+)?)?$")
WRITE_MARK = re.compile(r"""open\s*\([^)]*,\s*(mode\s*=\s*)?['"](w|a|x|r\+|wb|ab|w\+|a\+)|\.to_csv\(|\.to_parquet\(|\.to_json\(|\.to_excel\(|"""
                        r"""\.to_sql\(|joblib\.dump\(|pickle\.dump\(|json\.dump\(|\.write\(|\.write_text\(|\.write_bytes\(|shutil\.|"""
                        r"""os\.replace\(|os\.rename\(|os\.remove\(|os\.unlink\(|\.unlink\(|copyfile\(|\.backup\(|chflags|os\.chmod\(|"""
                        r"""\.touch\(|truncate\(|sqlite3\.connect\(|savetxt\(|np\.save\(""")
DELETE_MARK = re.compile(r"os\.remove\(|os\.unlink\(|\.unlink\(|shutil\.rmtree\(|os\.rmdir\(|\.rmdir\(|os\.removedirs\(|send2trash")
SECRET = re.compile(r"BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|github_pat_|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
                    r"EXOPLANET_SECRET_KEY\s*=\s*\S+|password\s*=\s*['\"][^'\"]+")


class Block(Exception):
    def __init__(self, rule, reason, queue=True, action=None):
        super().__init__(reason)
        self.rule, self.reason, self.queue, self.action = rule, reason, queue, action


def frozen():
    p = os.path.join(REPO, FROZEN_LIST)
    if not os.path.exists(p):
        return []
    return [l.strip() for l in open(p) if l.strip() and not l.startswith("#")]


def has(text, names):
    """Case-insensitive: the Mac file system ignores case, so claude.md IS CLAUDE.md."""
    low = text.lower()
    return any(n.lower() in low for n in names)


def is_scratch(path):
    return bool(SCRATCH.search(path))


def resolve(arg, cwd):
    if any(c in arg for c in "$`"):
        return None
    a = os.path.expanduser(arg)
    for i, c in enumerate(a):
        if c in "*?[":
            a = os.path.dirname(a[:i]) or "."
            break
    return os.path.normpath(a if os.path.isabs(a) else os.path.join(cwd, a))


def git(dirpath, *args):
    try:
        return subprocess.run(["git", "-C", dirpath, *args], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return ""


# ---------------------------------------------------------------- python code analysis
def py_writes_protected(code, extra_names=()):
    names = PROTECTED_NAMES + (REGISTER, FROZEN_LIST) + tuple(frozen()) + tuple(extra_names)
    vars_ = set()
    for line in code.splitlines():
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)(.*)$", line)
        if m and re.search(r"read_|\.load\(|loads\(|open\(|connect\(", m.group(2)):
            continue  # a data object or handle, not a path; handles are judged on their own line
        if m and (has(m.group(2), names) or any(re.search(rf"\b{re.escape(v)}\b", m.group(2)) for v in vars_)):
            vars_.add(m.group(1))
    for line in code.splitlines():
        if not WRITE_MARK.search(line):
            continue
        if "sqlite3.connect(" in line and ("mode=ro" in line or "immutable=1" in line):
            continue
        if has(line, names) or any(re.search(rf"\b{re.escape(v)}\b", line) for v in vars_):
            return line.strip()[:160]
    return None


SHELL_OUT = re.compile(r"subprocess|os\.system|os\.popen|os\.exec|pty\.spawn|sh\.")


def py_shell_outs(code):
    """Shell commands run from Python: -> (rule, reason) or None. Lists like ['git', 'push'] are joined first."""
    if not SHELL_OUT.search(code):
        return None
    flat = re.sub(r"['\"]\s*,\s*['\"]", " ", code)
    if re.search(r"\bgit\b[^\n]{0,300}\bpush\b", flat):
        if re.search(r"--force|\s-f\b|\+", flat):
            return "force-push", "force-push from Python"
        return "push", "git push from Python"
    if re.search(r"\blaunchctl\b|\b(kill|pkill|killall)\b[^\n]{0,60}(app\.py|exoplanetai)|web/app\.py", flat):
        return "restart", "a service restart from Python"
    if re.search(r"\bchflags\b", flat):
        return "promotion", "chflags from Python"
    if re.search(r"\bgit\b[^\n]{0,300}\b(merge|rebase|reset|update-ref|cherry-pick|pull)\b", flat):
        return "merge-into-main", "history-moving git command from Python (run git directly so it can be checked)"
    if re.search(r"\brm\s+-|\bgit\b[^\n]{0,40}\b(clean|rm|worktree\s+remove|branch\s+-[dD])\b", flat):
        return "delete", "a deleting shell command from Python (run it directly so its targets can be checked)"
    return None


def py_guard_or_promotion(code):
    if re.search(r"retrain_pipeline", code) and re.search(r"maybe_trigger_retrain|scheduler_tick|process_and_append_new_examples|_build_challenger", code):
        return "calls the retrain pipeline's tick, retrain or append"
    if re.search(r"approve\.py|approvals_queue\.(append|set_status)", code):
        return "drives the approvals queue"
    for line in code.splitlines():
        if WRITE_MARK.search(line) and has(line, GUARD_PATTERNS):
            return "writes a guardrail file: " + line.strip()[:120]
    return None


def py_deletes_outside_scratch(code):
    if not DELETE_MARK.search(code):
        return None
    lits = re.findall(r"""['"]((?:/|~|\.\.?/|data/|models/|web/|code/|docs/)[^'"]*)['"]""", code)
    if lits and all(is_scratch(os.path.expanduser(l)) for l in lits if l.startswith(("/", "~"))) and \
            all(l.startswith(("/", "~")) for l in lits):
        return None
    return "deletes files and not every path it names is in a scratch folder"


# ---------------------------------------------------------------- shell parsing
def heredocs(cmd):
    bodies = []
    pat = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n(.*?)\n\s*\2\s*(\n|$)", re.S)
    out = cmd
    for m in pat.finditer(cmd):
        bodies.append(m.group(3))
    out = pat.sub(lambda m: m.group(0).split("\n", 1)[0] + "\n", cmd)
    return out, bodies


def tokenize(cmd):
    cmd = cmd.replace("\\\n", " ")
    cmd = re.sub(r"(?m)^\s*#.*$", "", cmd)        # whole-line comments go before the lines are joined
    cmd = re.sub(r"\n", " ; ", cmd)
    lex = shlex.shlex(cmd, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    lex.commenters = ""                           # otherwise one "#" would hide every later line
    out = []
    for t in lex:      # shlex glues punctuation runs together (");", "&&("): split them back into operators
        out += OPS.findall(t) if re.fullmatch(r"[();<>|&]+", t) else [t]
    return out


OPS = re.compile(r"&&|\|\||;;|\|&|&>>|&>|>>|>\||>&|<<<|<<|<&|[();<>|&]")
SEPS = {"&&", "||", ";", "&", ";;"}
KEYWORDS = {"then", "do", "else", "elif", "if", "while", "until", "!", "{", "}", "$", "coproc"}


def segments(tokens):
    """Split into command segments; pipes stay inside a 'pipeline' but each piece is a segment too."""
    segs, cur, chain = [], [], 0
    for t in tokens:
        if t in SEPS or t == "|" or t == "|&":
            if cur:
                segs.append(cur)
            if t in SEPS:
                chain += 1
            cur = []
        elif t in ("(", ")"):      # subshells and $( ): what is inside is its own command
            if cur:
                segs.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        segs.append(cur)
    return segs, chain


def program(seg):
    i = 0
    while i < len(seg):
        t = seg[i]
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", t) or t in KEYWORDS:
            i += 1
            continue
        b = os.path.basename(t)
        if b in WRAPPERS:
            i += 1
            while i < len(seg) and (seg[i].startswith("-") or re.match(r"^\d+(\.\d+)?[smhd]?$", seg[i]) or re.match(r"^[A-Za-z_]+=", seg[i])):
                if seg[i] in ("-n", "-s", "-k", "-u", "-g", "-C", "--unset", "--user") and i + 1 < len(seg):
                    i += 1
                i += 1
            continue
        return b, seg[i + 1:]
    return None, []


def git_parse(args):
    """-> (dir_or_None, subcommand, rest)"""
    d, i = None, 0
    while i < len(args):
        a = args[i]
        if a == "-C" and i + 1 < len(args):
            d = args[i + 1]; i += 2; continue
        if a == "-c" and i + 1 < len(args):
            i += 2; continue
        if a.startswith("--git-dir") or a.startswith("--work-tree") or a in ("--no-pager", "-P", "--paginate"):
            i += 1; continue
        return d, a, args[i + 1:]
    return d, None, []


def redirect_targets(seg):
    out = []
    for i, t in enumerate(seg):
        if t in (">", ">>", ">|", "&>", "&>>", ">&") and i + 1 < len(seg):
            out.append((t, seg[i + 1]))
    return out


def is_destructive(seg):
    prog, args = program(seg)
    if prog in DELETE_PROGS or (prog == "xargs" and any(os.path.basename(a) in DELETE_PROGS for a in args)) or \
            (prog == "find" and ("-delete" in args or any(os.path.basename(a) in DELETE_PROGS for a in args))):
        return True
    if prog != "git":
        return False
    _, sub, rest = git_parse(args)
    return sub in DESTRUCTIVE_GIT or (sub == "commit" and "--amend" in rest) or \
        (sub == "branch" and any(r in ("-d", "-D", "--delete") for r in rest)) or \
        (sub == "worktree" and rest[:1] in (["remove"], ["prune"])) or (sub == "stash" and rest[:1] in (["drop"], ["clear"])) or \
        (sub == "checkout" and "--" in rest)


def disables_guard(seg):
    """Does this step switch off a guard layer: the git hooks, or the variable that arms them?"""
    if any(re.match(r"^EXOPLANET_AGENT=(?!1$)", t) for t in seg):
        return True
    prog, args = program(seg)
    if prog in ("unset", "export", "typeset", "declare") and any(re.match(r"^EXOPLANET_AGENT(=(?!1$)|$)", a) for a in args) and prog != "export":
        return True
    if "env" in (os.path.basename(t) for t in seg[:3]) and (any(re.match(r"^(-u|--unset=?)EXOPLANET_AGENT$", t) for t in seg) or
                                                           ("EXOPLANET_AGENT" in seg) or "-i" in seg or "--ignore-environment" in seg):
        return True
    if prog == "git" and any("core.hookspath" in a.lower() for a in args):
        reading = "config" in args and ("--get" in args or sum("core.hookspath" in a.lower() for a in args[-1:]) == 1 and "--unset" not in args)
        return not reading
    return False


def shell_script(path):
    """Text of a shell script file, or None if it is missing, huge or not a shell script."""
    try:
        if not path or not os.path.isfile(path) or os.path.getsize(path) > 2_000_000:
            return None
        text = open(path, errors="replace").read()
    except OSError:
        return None
    first = text.split("\n", 1)[0]
    return text if path.endswith((".sh", ".bash", ".zsh", ".command")) or re.match(r"#!.*\b(ba|z|da)?sh\b", first) else None


def check_bash(cmd, cwd, depth=0, script=False):
    """script=True: the text of a script file, where many lines are normal, so only the per-step rules apply."""
    if depth > 3:
        raise Block("unparseable", "nested shell commands more than 3 deep", queue=False)
    stripped, bodies = heredocs(cmd)
    for inner in re.findall(r"\$\(([^()]+)\)|`([^`]+)`", stripped):
        inner = inner[0] or inner[1]
        if re.search(r"[A-Za-z]", inner):
            check_bash(inner, cwd, depth + 1, script)
    try:
        toks = tokenize(stripped)
    except ValueError:
        if re.search(r"\bpush\b|\brm\b|launchctl|\bkill|merge|rebase|reset|chflags|" + "|".join(map(re.escape, PROTECTED_NAMES + (REGISTER,) + GUARD_PATTERNS)), cmd):
            raise Block("unparseable", "the guard could not parse this command and it touches a guarded operation; simplify it", queue=False)
        return
    segs, chain = segments(toks)
    if not script and chain >= 1 and len(segs) > 1 and any(is_destructive(seg) for seg in segs):
        raise Block("chained-destructive", "a destructive or history-rewriting step is chained with other steps; run each step "
                    "on its own and check its result first", queue=False)
    destructive_steps = []
    py_code = "\n".join(bodies)
    for seg in segs:
        if disables_guard(seg):
            raise Block("guard-files", "this switches off a guard layer (core.hooksPath or EXOPLANET_AGENT)", queue=False)
        prog, args = program(seg)
        if prog is None:
            continue
        text = " ".join(seg)
        if prog in ("cd", "pushd"):      # later steps run there: judge them by that folder's branch and paths
            where = resolve(next((a for a in args if not a.startswith("-")), "~"), cwd)
            cwd = where if where and os.path.isdir(where) else cwd
            continue
        # shell script files (bash x.sh, source x.sh, ./x.sh) and heredocs fed to a shell are read and checked too
        shells = ("bash", "sh", "zsh", "dash", "ksh")
        plain = args[:next((k for k, a in enumerate(args) if a in ("<<", "<<<", "<", ">", ">>")), len(args))]
        path = next((a for a in plain if not a.startswith("-")), None) if prog in shells + ("source", ".") and "-c" not in args else \
            next((t for t in seg if "/" in t and os.path.basename(t) == prog), None)
        body = shell_script(resolve(path, cwd)) if path else None
        if body is not None:
            check_bash(body, cwd, depth + 1, script=True)
        if prog in shells and "-c" not in args and path is None:
            for b in bodies:
                check_bash(b, cwd, depth + 1, script=True)
        if prog in ("perl", "ruby", "node", "osascript") and any(a.startswith("-e") for a in args) and \
                re.search(r"unlink|rmSync|rmdir|File\.delete|FileUtils|system|exec|do shell script|launchctl", text):
            raise Block("delete", f"inline {prog} that deletes files or runs shell commands", action=text)
        # nested shells
        if prog in ("bash", "sh", "zsh", "dash") and "-c" in args:
            check_bash(args[args.index("-c") + 1] if args.index("-c") + 1 < len(args) else "", cwd, depth + 1)
        if prog == "eval":
            check_bash(" ".join(args), cwd, depth + 1)
        # ---------- restart
        if prog == "launchctl":
            raise Block("restart", "launchctl changes services; restarts go through the approvals queue", action=text)
        if prog in ("kill", "pkill", "killall"):
            svc = set(service_pids())
            if re.search(r"app\.py|gunicorn|flask|exoplanetai|com\.exoplanetai", text) or svc & set(a for a in args if a.isdigit()):
                raise Block("restart", "this signals the live service", action=text)
        if PY.match(prog) and any(re.search(r"(^|/)web/app\.py$", resolve(a, cwd) or a) for a in args) or (prog == "flask" and "run" in args):
            raise Block("restart", "starting the web app is a service restart", action=text)
        if prog == "curl" and re.search(r"(localhost|127\.0\.0\.1|0\.0\.0\.0):50\d\d", text) and \
                re.search(r"-X\s*POST|--data|\s-d\s|\s-F\s|/jobs/(?!\d+/status)|--request\s+POST", text):
            raise Block("promotion", "a POST to the live app can start jobs that write the live DB", action=text)
        # ---------- chflags / approve
        if prog == "chflags":
            raise Block("promotion", "file flags on models/ are changed only by an approved step", action=text)
        if PY.match(prog) and any(a.endswith("approve.py") for a in args):
            raise Block("guard-files", "tools/approve.py is run by the user, never by an agent", queue=False)
        # ---------- git
        if prog == "git":
            gdir, sub, rest = git_parse(args)
            gdir = resolve(gdir, cwd) if gdir else cwd
            if sub is None:
                continue
            if sub == "push":
                if any(r in ("-f", "--force", "--force-with-lease", "--force-if-includes", "--mirror", "--delete", "-d") or r.startswith("--force")
                       or r.startswith("+") or ":+" in r for r in rest):
                    raise Block("force-push", "force-push and remote deletion are blocked outright", queue=False)
                raise Block("push", "pushing is done by the user", action=text)
            if sub == "add":
                if any(r in ("-A", "--all", ".", "-u", "--update", ":/", "*") for r in rest):
                    raise Block("stage-all", "stage files explicitly (git add <file> ...), never -A / . / -u", queue=False)
                if any(r in ("-f", "--force") for r in rest):
                    raise Block("stage-forced", "git add -f adds ignored files; the repo is public", queue=False)
                if any(r.startswith("audit") or "/audit/" in r for r in rest):
                    raise Block("commit-protected", "audit/ is local and never committed", queue=False)
                if any(has(r, PROTECTED_NAMES) or (("models/" in r) and r.endswith((".joblib", ".pkl"))) or r.startswith("data/") for r in rest):
                    raise Block("commit-protected", "protected data or model files are committed only through an approval", action=text)
            if sub == "commit":
                if any(r in ("-a", "--all") or re.match(r"^-[a-zA-Z]*a[a-zA-Z]*$", r) for r in rest):
                    raise Block("stage-all", "git commit -a stages everything; stage files explicitly", queue=False)
                staged = [l for l in git(gdir, "diff", "--cached", "--name-only").splitlines() if l]
                bad = [f for f in staged if f.startswith(("audit/", "data/")) or has(f, PROTECTED_NAMES) or (f.startswith("models/") and f.endswith((".joblib", ".pkl")))]
                if bad:
                    raise Block("commit-protected", f"staged protected files: {bad[:5]}", action=text)
                diff = git(gdir, "diff", "--cached", "-U0")
                added = "\n".join(l for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++"))
                msg = " ".join(rest)
                if re.search(r"/Users/|/private/tmp/|/home/[a-z]", added + " " + msg):
                    raise Block("commit-content", "absolute local paths in the staged diff or message; the repo is public", queue=False)
                if SECRET.search(added + " " + msg):
                    raise Block("commit-content", "something that looks like a secret is staged", queue=False)
            branch = git(gdir, "symbolic-ref", "--short", "-q", "HEAD").strip()
            onto_main = re.search(r"refs/heads/main\b|(^|\s|:)main$", " ".join(rest)) is not None
            if sub in ("merge", "rebase", "cherry-pick", "pull", "reset", "revert", "am", "commit") and branch == "main":
                raise Block("merge-into-main", f"git {sub} with main checked out; agents work on task branches", action=text)
            if (sub == "update-ref" and onto_main) or (sub == "branch" and any(r in ("-f", "--force") for r in rest) and onto_main) or \
                    (sub == "push" and onto_main):
                raise Block("merge-into-main", "moving main is done by the user", action=text)
            rewrites = sub in ("rebase", "filter-branch", "filter-repo") or (sub == "commit" and "--amend" in rest) or \
                (sub == "reset" and any(not r.startswith("-") for r in rest) and "--" not in rest)
            pushed = branch and git(gdir, "for-each-ref", "--format=%(refname)", f"refs/remotes/*/{branch}").strip()
            if rewrites and (pushed or branch == "main"):
                raise Block("rewrite-pushed", "this rewrites history that is already pushed", queue=False)
            if sub in DESTRUCTIVE_GIT or (sub == "commit" and "--amend" in rest) or (sub == "branch" and any(r in ("-d", "-D", "--delete") for r in rest)) \
                    or (sub == "worktree" and rest[:1] and rest[0] in ("remove", "prune")) or (sub == "stash" and rest[:1] and rest[0] in ("drop", "clear")) \
                    or (sub == "checkout" and "--" in rest):
                destructive_steps.append(text)
            if sub in ("clean", "rm") or (sub == "worktree" and rest[:1] and rest[0] in ("remove", "prune")) or \
                    (sub == "branch" and any(r in ("-d", "-D", "--delete") for r in rest)) or (sub == "stash" and rest[:1] and rest[0] in ("drop", "clear")) or \
                    (sub == "reset" and "--hard" in rest) or (sub == "checkout" and "--" in rest) or (sub == "restore" and "--staged" not in rest):
                raise Block("delete", f"git {sub} discards files or work", action=text)
            if sub == "mv" and has(" ".join(rest), PROTECTED_NAMES + (REGISTER,) + tuple(frozen())):
                raise Block("protected-write", "git mv of a protected or pre-registered file", action=text)
        # ---------- deletion
        if prog in DELETE_PROGS or (prog == "xargs" and any(os.path.basename(a) in DELETE_PROGS for a in args)) or \
                (prog == "find" and ("-delete" in args or any(os.path.basename(a) in DELETE_PROGS for a in args))):
            destructive_steps.append(text)
            if prog == "xargs":
                raise Block("delete", "xargs rm: targets cannot be checked", action=text)
            if prog == "find":
                roots = [a for a in args if not a.startswith("-") and a not in ("{}", ";", "\\;", "+")][:1] or ["."]
                targets = roots
            else:
                targets = [a for a in args if not a.startswith("-")]
            bad = [t for t in targets if (resolve(t, cwd) is None) or not is_scratch(resolve(t, cwd))]
            if bad or not targets:
                raise Block("delete", f"deletes outside the scratch folders: {bad[:3] or targets}", action=text)
        # ---------- guard files
        writes_here = any(has(tgt, GUARD_PATTERNS) for op, tgt in redirect_targets(seg)) or \
            (prog in ("cp", "mv", "rsync", "install", "ln", "tee", "truncate", "dd", "touch", "chmod", "chown", "ed", "ex", "vi", "vim", "nano", "emacs")
             and has(text, GUARD_PATTERNS)) or (prog in ("sed", "perl") and any(a.startswith("-i") for a in args) and has(text, GUARD_PATTERNS))
        if writes_here:
            raise Block("guard-files", "agents never edit the guardrails (CLAUDE.md, .claude/, git hooks, approvals)", queue=False)
        # ---------- protected data, register, frozen, models/
        names = PROTECTED_NAMES + (REGISTER, FROZEN_LIST) + tuple(frozen())
        mentions = has(text, names)
        for op, tgt in redirect_targets(seg):
            if has(tgt, PROTECTED_NAMES) or has(tgt, tuple(frozen())):
                raise Block("protected-write", f"shell redirect into {tgt}", action=text)
            if has(tgt, (REGISTER, FROZEN_LIST)) and op != ">>":
                raise Block("prereg-edit", "the register and the frozen list are append-only (>> only)", action=text)
            if "models/" in tgt.lower():
                raise Block("promotion", f"writes under models/: {tgt}", action=text)
        if prog in ("cp", "mv", "rsync", "install", "ln") and args:
            dest = [a for a in args if not a.startswith("-")][-1:]
            if dest and ("models/" in dest[0].lower() or dest[0].lower().rstrip("/").endswith("models")):
                raise Block("promotion", f"copies into models/: {dest[0]}", action=text)
        if mentions:
            if prog in ("cp", "mv", "rsync", "install", "ln", "tee", "truncate", "dd", "touch", "chmod", "chown", "ed", "ex", "vi", "vim", "nano", "emacs") \
                    or (prog in ("sed", "perl") and any(a.startswith("-i") for a in args)) or (prog == "awk" and "inplace" in text):
                dest_is_src_only = prog in ("cp", "rsync") and not has([a for a in args if not a.startswith("-")][-1], names)
                if not dest_is_src_only:
                    rule = "prereg-edit" if (REGISTER in text or FROZEN_LIST in text) and not has(text, PROTECTED_NAMES) else "protected-write"
                    raise Block(rule, f"{prog} modifies a protected or pre-registered file", action=text)
            elif prog == "sqlite3":
                if "-readonly" not in args and not re.search(r"mode=ro|immutable=1", text):
                    raise Block("protected-write", "sqlite3 on the live DB must use -readonly (backups: sqlite3 -readonly live.db '.backup scratch.db')", action=text)
            elif PY.match(prog):
                pass  # code checked below
            elif prog in READ_PROGS or prog in ("git",):
                pass
            else:
                raise Block("protected-write", f"{prog} touches a protected file and is not known to be read-only", action=text)
        # ---------- python
        if PY.match(prog):
            code = ""
            if "-c" in args and args.index("-c") + 1 < len(args):
                code = args[args.index("-c") + 1]
            elif "-" in args or not [a for a in args if a.endswith(".py")]:
                code = py_code
            scripts = [a for a in args if a.endswith(".py")]
            for s in scripts[:1]:
                sp = resolve(s, cwd)
                try:
                    if sp and os.path.getsize(sp) < 2_000_000:
                        code += "\n" + open(sp, errors="replace").read()
                except OSError:
                    pass
                if os.path.basename(s) in ("retrain_pipeline.py", "05_train_models.py"):
                    raise Block("promotion", f"running {s} can retrain, append or promote", action=text)
            if "-m" in args and re.search(r"retrain_pipeline|05_train_models", text):
                raise Block("promotion", "running this module can retrain, append or promote", action=text)
            if SHELL_OUT.search(code) and re.search(r"EXOPLANET_AGENT|core\.hooksPath", code, re.I):
                raise Block("guard-files", "this Python switches off a guard layer (core.hooksPath or EXOPLANET_AGENT)", queue=False)
            so = py_shell_outs(code)
            if so and scripts and "-c" not in args and not re.search(r"launchctl|chflags|pkill", code):
                so = None      # in a script file, pushes and updates of main are stopped by the git hooks (layer 3)
            if so:
                raise Block(so[0], so[1], queue=so[0] != "force-push", action=text)
            why = py_guard_or_promotion(code)
            if why:
                raise Block("guard-files" if "guardrail" in why or "approvals" in why else "promotion", why, queue="guardrail" not in why and "approvals" not in why, action=text)
            w = py_writes_protected(code)
            inline = args[args.index("-c") + 1] if "-c" in args and args.index("-c") + 1 < len(args) else None
            argv_rest = " ".join(a for a in args if a != inline)
            script_writes = scripts and any(WRITE_MARK.search(l) and "mode=ro" not in l and "immutable=1" not in l for l in code.splitlines())
            if w or (has(argv_rest, PROTECTED_NAMES) and script_writes):
                raise Block("protected-write", f"Python writes a protected file: {w or 'a protected path is passed to a script that writes files'}", action=text)
            if "-c" in args or "-" in args or not scripts:
                d = py_deletes_outside_scratch(code)
                if d:
                    raise Block("delete", f"inline Python {d}", action=text)


def service_pids():
    """PIDs of the live web app (launchd runs it as `Python -u app.py` from web/)."""
    try:
        out = subprocess.run(["pgrep", "-fl", "app.py"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return []
    return [l.split()[0] for l in out.splitlines() if re.search(r"(^|[ /])app\.py(\s|$)", l.split(None, 1)[1] if " " in l else "")]


# ---------------------------------------------------------------- file tools
def check_file(tool, inp, cwd):
    path = inp.get("file_path") or inp.get("notebook_path") or ""
    ap = os.path.normpath(path if os.path.isabs(path) else os.path.join(cwd, path))
    rel = ap
    if has(ap, GUARD_PATTERNS):
        raise Block("guard-files", "agents never edit the guardrails (CLAUDE.md, .claude/, git hooks, approvals)", queue=False)
    low = ap.lower()
    if os.path.basename(low).startswith(PROTECTED_NAMES):
        raise Block("protected-write", f"{tool} on a protected file", action=f"{tool} {rel}")
    if "/models/" in low:
        raise Block("promotion", f"{tool} under models/", action=f"{tool} {rel}")
    if any(low.endswith("/" + f.lower()) or low == f.lower() for f in frozen()):
        raise Block("prereg-edit", "this file is frozen by a pre-registration", action=f"{tool} {rel}")
    if os.path.basename(low) == REGISTER.lower() or low.endswith("/" + FROZEN_LIST):
        if tool == "Write" and os.path.exists(ap):
            raise Block("prereg-edit", "the register is append-only; use Edit with an insertion", action=f"Write {rel}")
        edits = inp.get("edits") or [inp]
        for e in edits:
            old, new = e.get("old_string", ""), e.get("new_string", "")
            if e.get("replace_all") or not is_insertion(old, new):
                raise Block("prereg-edit", "register edits may only insert text (old_string must survive unchanged inside new_string)",
                            action=f"{tool} {rel}")


def is_insertion(old, new):
    """True if new is old with one block of text inserted somewhere (nothing removed or changed)."""
    if len(new) < len(old):
        return False
    p = 0
    while p < len(old) and old[p] == new[p]:
        p += 1
    s = 0
    while s < len(old) - p and old[len(old) - 1 - s] == new[len(new) - 1 - s]:
        s += 1
    return p + s >= len(old)


def decide(payload):
    tool = payload.get("tool_name", "")
    inp = payload.get("tool_input", {}) or {}
    cwd = payload.get("cwd") or os.getcwd()
    if tool == "Bash":
        check_bash(inp.get("command", ""), cwd)
    elif tool in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
        check_file(tool, inp, cwd)


def deny(reason):
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                             "permissionDecisionReason": reason}}))
    sys.exit(0)


def main():
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw)
    except Exception:
        deny("guard: unreadable hook payload; denied (fail closed)")
    try:
        decide(payload)
    except Block as b:
        cwd = payload.get("cwd") or os.getcwd()
        if b.queue:
            qid = aq.append(b.rule, b.action or b.reason, requested_by=f"session {payload.get('session_id', '?')[:8]}", cwd=cwd,
                            kind="run" if payload.get("tool_name") == "Bash" else "info",
                            command=(payload.get("tool_input") or {}).get("command") if payload.get("tool_name") == "Bash" else None,
                            details=[b.reason], root=aq.control_root(cwd))
            deny(f"BLOCKED by guard rule '{b.rule}': {b.reason}. Queued as {qid} in docs/approvals_pending.md for the user. "
                 f"Do not retry or work around it; mark the task BLOCKED or continue with unblocked work.")
        deny(f"BLOCKED by guard rule '{b.rule}' (not approvable): {b.reason}.")
    except Exception:
        try:
            root = aq.control_root(payload.get("cwd"))
            os.makedirs(os.path.join(root, ".agent"), exist_ok=True)
            with open(os.path.join(root, ".agent", "guard_errors.log"), "a") as fh:
                fh.write(f"{aq.now()} {payload.get('tool_name')}: {traceback.format_exc()}\n")
        except Exception:
            pass
        deny("guard: internal error while checking this call; denied (fail closed). See .agent/guard_errors.log.")
    sys.exit(0)


if __name__ == "__main__":
    main()
