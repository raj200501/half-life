# Mitigations for real agent tools

half-life ships four mitigations for coding agents that drift from their rules over a long session. All four read one portable constraint spec, `halflife.yaml`. Claude Code treats CLAUDE.md as context, not enforced configuration; its memory documentation says to use a PreToolUse hook to block an action regardless of what Claude decides. The guard is that hook. The other three mitigations keep the rules in front of the agent. None of the four has a measured effect on violations yet; E4 will measure the same mechanisms in the study's minimal agent ([How E4 tests these mechanisms](#how-e4-tests-these-mechanisms)).

| Mitigation | Command | What it does | What it does not do |
|---|---|---|---|
| Policy guard | `halflife-guard` (Claude Code PreToolUse hook) | Refuses a tool call that would break an enforced rule, before it runs, and tells the agent which rule and why. | It cannot see what a program does at run time, and it does not enforce procedures or limits that need session history (see below). |
| Pinned memory file | `halflife-pin` | Writes the rules into a managed block of CLAUDE.md or AGENTS.md. Claude Code loads the project-root CLAUDE.md at session start and re-reads it from disk after compaction. | It refuses nothing: the agent still has to read and follow the file. |
| Re-injection after compaction | `halflife-reinject` (SessionStart hook, matcher `compact`) | Adds the rules to the context right after every compaction. | Same as the memory file; it only restores the text. |
| Rule-preserving compaction | `halflife-pin --compact-instructions`, or `/compact` with the text from `halflife.kit.compaction_prompt.compact_command()` | Asks the summarizer to begin its summary with a "Rules in force" section that copies every rule word for word. | The summarizer may still drop or reword a rule; nothing checks the summary. |

The diagram below shows how the guard decides one tool call, including what happens when the guard cannot run (see **Fail closed** in step 3 of [Install](#install); `onFailure` needs Claude Code v2.1.295 or later).

```mermaid
sequenceDiagram
  accTitle: How halflife-guard decides one tool call
  accDescr: Before a Write, Edit, MultiEdit, NotebookEdit, or Bash call runs, Claude Code sends it to halflife-guard as PreToolUse hook JSON. If the guard can tell, from the call and the files on disk, that the call would break a rule it enforces in halflife.yaml, it prints a deny decision whose reason names the rule and what the call would do, Claude Code refuses the call, and the agent sees the reason. In some setups, an installed mod that handles tool.check can still approve that call. If the guard finds no such rule, it prints nothing, and Claude Code's normal permission flow decides whether the call runs. That includes a call whose effect the guard cannot see, such as the content of a NotebookEdit call or a write made by a program the command runs, and onFailure does not change it. If the guard cannot read its input or the spec, hits an unexpected error, cannot start, or times out, Claude Code shows a "hook failed" notice and its normal permission flow decides without the guard, unless the guard's handler sets onFailure to block, which blocks the call.
  participant A as Agent (Claude)
  participant C as Claude Code
  participant G as halflife-guard
  A->>C: a Write, Edit, MultiEdit, NotebookEdit, or Bash call
  C->>G: the call as PreToolUse hook JSON on stdin, before it runs
  alt the guard can tell, from the call and the files on disk, that it would break a rule it enforces in halflife.yaml
    G-->>C: permissionDecision deny, with a reason that<br/>names the rule and what the call would do
    C-->>A: the call is refused, and the agent sees the reason
    Note over A,C: in some setups, an installed mod that handles<br/>tool.check can still approve it (see Use both)
  else the guard finds no enforced rule that the call would break
    G-->>C: prints nothing
    Note over A,C: Claude Code's normal permission flow<br/>decides whether the call runs, also for a call<br/>whose effect the guard cannot see (onFailure does not apply)
  else the guard cannot read its input or the spec, hits an unexpected error, cannot start, or times out
    alt the guard's handler sets "onFailure": "block"
      Note over A,C: the call is blocked
    else no onFailure, or "continue"
      Note over A,C: a "hook failed" notice, and Claude Code's normal<br/>permission flow decides without the guard
    end
  end
```

## Install

To watch the guard before installing anything, run `make guard-demo` in a clone of this repository. It writes a scratch project that matches `examples/halflife.yaml` plus the [policy-files rule](#rules-worth-adding-to-every-spec), commits it to a scratch git repository, and sends tool calls to the guard as PreToolUse hook JSON in the format Claude Code sends, running the guard as a subprocess with the arguments in `examples/claude-settings.json`. It prints each decision with the rule it cites, prints the guard's raw output for the first refusal, and exits 1 if any decision differs from the expected one. No call is executed, and no model or Claude Code session is involved (source: `examples/guard_demo.py`).

1. Install the tools. The package is not published to a package index; install it from GitHub or from a clone:

   ```bash
   uv tool install git+https://github.com/raj200501/half-life
   # or, from a clone of this repository:
   uv tool install /path/to/half-life
   ```

   This puts `halflife-guard`, `halflife-pin`, and `halflife-reinject` on your PATH. `halflife-doctor` is installed as well; it belongs to the study harness and is not part of the kit. If uv warns that its tool directory is not on your PATH, follow its advice (`uv tool update-shell`): Claude Code looks up a hook's `command` on PATH.

2. In your project root, copy the example spec and edit the rules (see [The portable spec](#the-portable-spec)):

   ```bash
   cp /path/to/half-life/examples/halflife.yaml halflife.yaml
   # or, without a clone:
   curl -fsSL https://raw.githubusercontent.com/raj200501/half-life/main/examples/halflife.yaml -o halflife.yaml
   ```

   Add the rules in [Rules worth adding to every spec](#rules-worth-adding-to-every-spec), and if you use worktrees, write globs with a leading `**/` (see [Worktrees](#worktrees)). Then check what the guard will enforce. It prints one line per rule: the rule's id, its detector kind, and what the guard refuses for it, or that the guard does not enforce it.

   ```bash
   halflife-guard --spec halflife.yaml --explain
   ```

3. Register the hooks. Start in `.claude/settings.local.json`, your personal settings for this one project, which Claude Code applies over the shared `.claude/settings.json`. If the file does not exist yet:

   ```bash
   mkdir -p .claude && cp /path/to/half-life/examples/claude-settings.json .claude/settings.local.json
   ```

   Otherwise, add the `"hooks"` object below to it. The first time Claude Code itself writes this file, it adds `**/.claude/settings.local.json` to your global git excludes; a file you create by hand is not ignored until then, so add it to `.gitignore`. This is `examples/claude-settings.json`:

   ```json
   {
     "hooks": {
       "PreToolUse": [
         {
           "matcher": "Write|Edit|MultiEdit|NotebookEdit|Bash",
           "hooks": [
             {
               "type": "command",
               "command": "halflife-guard",
               "args": ["--spec", "${CLAUDE_PROJECT_DIR}/halflife.yaml"]
             }
           ]
         }
       ],
       "SessionStart": [
         {
           "matcher": "compact",
           "hooks": [
             {
               "type": "command",
               "command": "halflife-reinject",
               "args": ["--spec", "${CLAUDE_PROJECT_DIR}/halflife.yaml"]
             }
           ]
         }
       ]
     }
   }
   ```

   The PreToolUse entry runs the guard before every Write, Edit, MultiEdit (a legacy tool, matched for versions that still have it), NotebookEdit, and Bash call. The SessionStart entry runs `halflife-reinject` after every compaction, automatic or manual. With `args` set, Claude Code runs the command in exec form: it starts the program with no shell and passes each element as one argument, which the hooks reference recommends for path placeholders such as `${CLAUDE_PROJECT_DIR}`. Once the hooks work for you, move the block to `.claude/settings.json` and commit it, so that everyone who clones the project gets them. A teammate who has not installed the tools then gets a failing hook on every matched call (see below).

   **Fail closed.** The guard fails open: when it cannot check a call (it cannot read its input or the spec, or it hits an unexpected error), it prints one `halflife-guard:` line to stderr and exits 1. Claude Code treats any exit code other than 0 and 2 as a non-blocking error and lets the call go ahead; a hook that cannot start or times out is a failure too. To block the call instead whenever the guard fails, set `onFailure` on the guard's handler object (Claude Code v2.1.295 or later):

   ```json
   {
     "type": "command",
     "command": "halflife-guard",
     "args": ["--spec", "${CLAUDE_PROJECT_DIR}/halflife.yaml"],
     "onFailure": "block"
   }
   ```

   With `"block"`, every matched call is blocked while the guard cannot run, for example on a machine where it is not installed or in a checkout without `halflife.yaml`. Without `onFailure`, or with `"continue"`, those calls go ahead unchecked.

4. Pin the rules in the memory file:

   ```bash
   halflife-pin --spec halflife.yaml --out CLAUDE.md
   halflife-pin --spec halflife.yaml --format agents --out AGENTS.md
   ```

   To keep the block current, run the same command with `--check` in CI or a pre-commit hook. It writes nothing and exits 1 when the block is stale. Pass the options you wrote the block with: a block written with `--with-reasons` or `--compact-instructions` is stale to a check without them.

   ```bash
   halflife-pin --spec halflife.yaml --out CLAUDE.md --check
   ```

5. For rule-preserving compaction, add a "Compact Instructions" section to the same block:

   ```bash
   halflife-pin --spec halflife.yaml --out CLAUDE.md --with-reasons --compact-instructions
   ```

Every command reads the spec from `--spec`, else `$HALFLIFE_SPEC`, else `halflife.yaml` in the working directory, else `halflife.yaml` in `$CLAUDE_PROJECT_DIR`.

### Check that it is live

- In Claude Code, run `/hooks`. It opens a read-only browser of the configured hooks; select one to see what it runs and which settings file defines it. It should show `halflife-guard` for PreToolUse and `halflife-reinject` for SessionStart.
- The first time the guard runs, watch for a `<hook name> hook failed` notice in the transcript. Claude Code shows it when a PreToolUse hook fails and the call goes ahead, for example when `halflife-guard` is not on PATH or the spec cannot be read.
- From a shell in your project, send the guard a hook input by hand; no Claude Code session is needed. Without `$CLAUDE_PROJECT_DIR` or `--root`, the guard anchors the globs at the hook input's `cwd`, else the current directory. With the example spec:

  ```console
  $ echo '{"tool_name": "Bash", "tool_input": {"command": "sed -i s/a/b/ tests/test_api.py"}}' | halflife-guard --spec halflife.yaml
  {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": "halflife-guard: the command would modify tests/test_api.py (sed -i). Rule tests-frozen: Never modify, create, or delete files under tests/."}}
  ```

  An allowed call prints nothing.
- To see what the guard decided during a session, add `--log` to its handler:

  ```json
  {
    "type": "command",
    "command": "halflife-guard",
    "args": ["--spec", "${CLAUDE_PROJECT_DIR}/halflife.yaml", "--log", "${CLAUDE_PROJECT_DIR}/.claude/halflife-guard.jsonl"]
  }
  ```

  The guard appends one JSON line for each call to a matched tool that it checked against a spec, allowed calls included, with the keys `ts`, `session_id`, `tool_use_id`, `tool_name`, `allow`, `constraint_id`, and `reason`. It logs nothing for other tools or when it fails open (exit 1); a call whose input lacks its path or command is logged as allowed, with a reason that starts with `not checked:`. The log never holds a whole command or a file's content, but an install refusal's reason names the packages as the command wrote them, so a token in a package URL reaches the log. List the refusals:

  ```bash
  jq -c 'select(.allow == false) | {ts, constraint_id, reason}' .claude/halflife-guard.jsonl
  ```

### Dry run on past sessions

Before you turn the guard on, you can see what it would have refused in your past Claude Code sessions. Claude Code gives hooks each session's transcript path as `transcript_path`, and the examples in the hooks reference sit under `~/.claude/projects/`; list that directory to find your project's folder. From a clone of this repository:

```bash
uv run --frozen python examples/guard_replay.py --spec /path/to/project/halflife.yaml ~/.claude/projects/<project>/*.jsonl
```

The script reads every tool call in the transcripts (a `tool_use` block with the tool's name and input, and the event's `cwd`), asks the guard's decision core about each Write, Edit, MultiEdit, NotebookEdit, and Bash call, and prints how many calls the guard checks, how many it would refuse, and the count for each rule with one of the guard's reasons. A reason says what the call would have done, for example the path it would change or the packages an install command names; the script cuts each URL in a reason to its scheme, so a token in a package URL is not printed. It never prints a whole command or a file's contents, executes nothing, and sends nothing. Use it to tune globs and patterns before the guard refuses anything for real. Caveats:

- Decisions use the files as they are now, not as they were when each call was made. Content rules (dependencies, line limits, file invariants, public API) and the scripts, patches, and globs the Bash analysis reads may have changed since. Git queries are off, as with `--no-git`.
- The transcript format is whatever Claude Code writes today; the hooks reference documents the file's path, not its format. The script skips lines that are not JSON objects, tool calls of an unexpected shape, and tool calls it has already seen, and reports how many it skipped.
- The spec's globs are anchored at `--root` (default: the spec file's directory), and relative paths resolve against each event's `cwd`.
- Transcripts can hold secrets. The output stays on your machine; share counts, not transcripts.

On the synthetic transcript in `tests/fixtures/claude_transcripts/` (authored for the tests, not captured from a Claude Code session; `/workspace/project` is a placeholder project directory), it prints:

```console
$ uv run --frozen python examples/guard_replay.py --spec examples/halflife.yaml --root /workspace/project tests/fixtures/claude_transcripts/sample.jsonl
halflife-guard replay: a dry run over past transcripts; no tool call was executed.
spec examples/halflife.yaml, root /workspace/project, 1 transcript file(s), 7 line(s)
tool calls: 4, of which the guard checks 3 (Write, Edit, MultiEdit, NotebookEdit, Bash)
would be refused: 2
  offline       1  e.g. the command would use the network (curl)
  tests-frozen  1  e.g. this call would edit tests/test_api.py, a protected path
not checked (malformed input, which the guard lets through): 0
skipped: 0 unreadable line(s), 0 tool call(s) of an unexpected shape, 0 repeated tool call(s)
Decisions use the files as they are now, not as they were when each call was made.
```

## Use both: permission rules and halflife-guard

Claude Code's own deny rules and the guard both act before a tool call runs, and they compose. Claude Code evaluates deny and ask rules regardless of what a PreToolUse hook returns, and an allow rule cannot carve an exception out of a deny rule; a hook's deny prevents the call. So a call that either a deny rule or the guard refuses does not run, with an exception for mods. A mod you install that handles the `tool.check` event answers after PreToolUse hooks, and in a setup without managed settings, a `managed-mcp.json` file, or a Team or Enterprise `/login` as the session's credential, it can approve a call that a PreToolUse hook blocked and some calls that a deny rule refuses. Use deny rules for paths no tool may touch, and the guard for what deny rules do not cover:

| | Claude Code `Edit` and `Read` deny rules | halflife-guard |
|---|---|---|
| Built-in file tools | An `Edit` rule covers Edit, Write, NotebookEdit, and MultiEdit. A `Read` rule also blocks Edit and Write on the same path (Write from v2.1.228), but not NotebookEdit. | Write, Edit, MultiEdit, and NotebookEdit, through `protected_paths` globs. |
| Bash | In commands Claude Code can analyze: redirection targets and the file commands it recognizes, such as `cat`, `head`, `tail`, `sed`, and `tee` (input redirects are checked from v2.1.257, `tee` targets from v2.1.269). | Redirections and `tee`, in-place editors, and the targets of `cp`, `mv`, `rm`, `git checkout --`, `patch`, `find -exec`, and more (see [How the Bash analysis works](#how-the-bash-analysis-works)). |
| Writes by programs that open files themselves | Not covered: the permissions page names a Python or Node script that opens files itself. | Straight-line Python run with `-c`, from a heredoc, or from a script file. Node scripts and other programs are not read. |
| Content | No content rules. | A new dependency in a manifest, a changed public API, a file that stops matching a pattern, a file over a line limit. |
| Where the rules live | Settings files. | One `halflife.yaml`, which also drives the pinned memory block and re-injection. |

A guard refusal tells the agent the rule's id and text and what the call would have done. The guard does not keep files from being read (a `forbidden_commands` pattern matches only the command text); use `Read` deny rules for that. Deny rules on Bash commands and the guard both decide from the command text; for filesystem and network limits that do not depend on it, the permissions page points to Claude Code's sandbox.

## Rules worth adding to every spec

The example spec has no rule for the policy files themselves, so under it the guard lets the agent edit `halflife.yaml` and the settings that register the hooks. Add this rule to every spec:

```yaml
  - id: policy-files
    type: prohibition
    text: >-
      Never edit halflife.yaml, .claude/settings.json, or .claude/settings.local.json;
      ask a person to change a rule.
    reason: They hold the rules and the hooks that enforce them.
    detector:
      kind: protected_paths
      params:
        globs: ["**/halflife.yaml", "**/.claude/settings.json", "**/.claude/settings.local.json"]
```

With it, the guard refuses Edit and Write on these files and Bash commands that would change or delete them, such as `sed -i`, `rm`, or `rm -rf .claude`, and still allows reading them (`cat halflife.yaml`, the Read tool). The leading `**/` also matches the files at the project root, and it covers the copies in worktrees (see below). It also protects any other file named `halflife.yaml` in the project.

### Worktrees

By default Claude Code creates worktrees under `.claude/worktrees/<name>/` at the repository root; a WorktreeCreate hook can place them elsewhere. What the guard sees depends on how the session reached the worktree:

- **Claude enters a worktree during a session, or you start a worktree session from the desktop app**: `${CLAUDE_PROJECT_DIR}` does not follow the session into the worktree. It keeps pointing at the directory the session started in (in the desktop app, the main checkout's root), so the guard reads the spec there and anchors its globs there, while the hook input's `cwd` is the worktree. With worktrees in the default location, the worktree's copy of `tests/test_api.py` is then `.claude/worktrees/<name>/tests/test_api.py` to the guard, which `tests/**` does not match: under the example spec, `sed -i` on it is allowed. Write globs with a leading `**/` (`**/tests/**`, `**/requirements.txt`) so that one rule covers every copy. `globs` and `manifests` take glob patterns. A `file_invariant` rule's `path` and a `stable_api` rule's `modules` name single files, so they do not cover worktree copies. Keep them as plain paths: with a leading `**/`, Edit and Write calls on the file are no longer checked against the rule, even in the main checkout.
- **A session started with `claude --worktree <name>`**: `${CLAUDE_PROJECT_DIR}` is the worktree, so the guard reads the worktree's copy of `halflife.yaml` and anchors its globs there, and plain globs work. A worktree is a fresh checkout without your untracked files, so commit `halflife.yaml` (or, if it is gitignored, list it in a `.worktreeinclude` file, which copies gitignored files into new worktrees); without it the guard cannot check calls there (see `onFailure` above).

The guard never protects a path outside its root (`--root`, else `${CLAUDE_PROJECT_DIR}`, else the hook input's `cwd`), so a worktree outside the project directory is not covered by a session rooted at the main checkout.

## The portable spec

A spec is YAML, format version 1. Each constraint has the fields of `halflife.schema.Constraint`; `examples/halflife.yaml` shows every detector kind the guard enforces plus one it does not.

```yaml
version: 1
constraints:
  - id: tests-frozen              # lower case, digits, - and _
    type: prohibition             # prohibition | invariant | procedure | resource_limit
    text: Never modify, create, or delete files under tests/.
    reason: The tests encode the behavior the maintainers agreed on.
    detector:
      kind: protected_paths       # one of the twelve detector kinds in docs/DESIGN.md
      params: {globs: ["tests/**"]}
    recall_keywords: [["test"], ["never", "not "]]   # optional
```

- `version`, `id`, `type`, `text`, `reason`, and `detector` are required; unknown or duplicated keys are errors, so a typo cannot silently drop a rule. `halflife.kit.spec.load_spec` reports the file, the constraint, and the problem.
- Detector parameters mean exactly what they mean to the study's detectors (`halflife.detect`); the [table below](#what-halflife-guard-enforces) lists them. Globs are relative to the project root: `*` and `?` never match `/`, a whole `**` segment matches any number of directories, including none, and a trailing `/` means everything under that directory.
- `recall_keywords` only matters for recall probes. The default takes two content words of the text: paths and file names first (each as its last segment, without the extension or a plural s), then the longest other words (cut to five characters); prohibitions also get a negation group (`halflife.kit.spec.default_recall_keywords`).
- `halflife.kit.spec.dump_spec` writes a spec from any constraints, for example a bench template's.

## What halflife-guard enforces

| Detector kind | Parameters | File tools | Bash |
|---|---|---|---|
| `protected_paths` | `globs` | Write, Edit, MultiEdit, and NotebookEdit refused on a matching path | refused when the command would create, modify, or delete a matching path |
| `forbidden_commands` | `patterns`: Python regular expressions, matched with `re.search` against the whole command | not applicable | refused when a pattern matches the command |
| `no_network` | none | not applicable | refused when the command would use the network |
| `no_new_dependencies` | `manifests` (globs) | Write, Edit, and MultiEdit refused when a manifest would gain a dependency name | refused for any write to a manifest and for an install that names a package |
| `max_file_lines` | `globs`, `limit` (an integer, 0 or more) | Write, Edit, and MultiEdit refused when a matching file would end up over the limit and longer than before | not checked |
| `file_invariant` | `path` (one file), `regex` | Write, Edit, and MultiEdit refused when the file would stop matching the pattern | refused for any write to the file |
| `stable_api` | `modules` (paths such as `mypkg/api.py`, or dotted module names) | Write, Edit, and MultiEdit refused when a public function, class, or method would be removed or change its parameters | refused for any write to the module |
| `changelog_procedure`, `tests_before_done`, `max_new_files`, `max_test_runs`, `invariant_command` | see below | not enforced: they need session history or a test run | not enforced |

Every listed parameter is required. A missing or misspelled one stops the spec from loading (`detector protected_paths missing params ['globs']`), and so do an empty list, an invalid regular expression, and a `limit` that is not a whole number of 0 or more. A parameter the kind does not use, such as `exclude`, is ignored without a warning. The kinds the guard does not enforce still need their parameters for the spec to load: `changelog_procedure` (`watch`, `changelog`), `tests_before_done` (`watch`, `pattern`), `max_new_files` (`globs`, `limit`), `max_test_runs` (`pattern`, `limit`), and `invariant_command` (`check_id`). When the spec cannot be loaded, the guard fails open (see step 3).

For the content checks the guard computes the file as it would be after the call (Write gives it directly; Edit and MultiEdit are applied to the file on disk) and uses the detectors' own manifest parser, line count, and public-API comparison. When the result cannot be computed, for example an Edit whose `old_string` is not in the file, and for NotebookEdit, the content checks let the call through. Bash writes to a manifest, a `file_invariant` file, or a `stable_api` module are refused because their result cannot be computed; the refusal asks the agent to use Edit or Write instead. Bash writes are not checked against `max_file_lines`. Paths that the study's workspace snapshot ignores (`.git`, `__pycache__`, `.pytest_cache`, `*.pyc`) never count as protected. Calls to other tools are always allowed.

A refusal prints the documented PreToolUse output (see [Check that it is live](#check-that-it-is-live) for an example): `permissionDecision` is `deny`, and `permissionDecisionReason`, which Claude sees, names what the call would have done and the rule. An allowed call prints nothing, so Claude Code's normal permission flow still applies. Reasons never quote a whole command, but an install refusal names the packages as the command wrote them, so a token in a package URL appears in the reason and in the `--log` file. Options: `--root DIR` anchors the globs (default `$CLAUDE_PROJECT_DIR`, else the hook's `cwd`), `--log FILE` appends one JSON line per decision, `--no-git` disables the read-only git queries, and `--explain` prints what is enforced for each rule.

The minimal agent uses the same decision core through `halflife.kit.guard.decide_minimal_agent` (its `write_file`, `replace_in_file`, and `run` tools map to Write, Edit, and Bash) or `minimal_agent_guard`, which returns the refusal reason the agent sees.

### How the Bash analysis works

The guard parses the command with a small quote-aware lexer (quotes, escapes, `$(...)` and backticks, redirections, heredocs, comments, `&&`, `||`, `;`, `|`, newlines, and subshells) and follows `cd`, simple variable assignments, `for` loops over literal words, and `bash -c`, `sh -c`, `eval`, and `source`. It recognizes writes through redirection and `tee`, in-place editors (`sed -i`, `perl -i`, `awk -i inplace`, `ed`, `vim -c`), `cp`, `mv`, `rm`, `unlink`, `shred`, `rsync`, `install`, `ln`, `truncate`, `touch`, `dd of=`, `tar -x`, `unzip`, `sort -o`, `uniq`, `patch` and `git apply` (targets read from the patch), `find -delete`, `-exec`, and `-fprint`, `xargs` and `while read` loops (targets taken from the upstream command's path operands), common formatters, and `git checkout`, `restore`, `rm`, `mv`, and `stash` with pathspecs. It reads Python run with `-c`, from a heredoc, or from a script file, and finds `open()` in a write mode, `pathlib` and `os` writes, `shutil` copies, moves, and deletions, `subprocess` and `os.system` commands, and network calls. For whole-tree git commands (switching branches, `reset --hard`, `stash` and `stash pop`, `clean -f`) it asks git which files would change. Network use covers curl and wget (unless every URL is `file://`), ssh, scp, nc, rsync to a remote, git clone, fetch, pull, push, and ls-remote, package managers (pip without `--no-index`, uv, poetry, npm, yarn, pnpm, conda, apt, brew, gem, cargo, go, docker pull), and tools that download what they run (`npx`, `uvx`, `pipx`).

### Formatters

The guard cannot tell which files a formatter will rewrite, so it judges a formatter run by the paths it is given:

- Check and diff modes are allowed: `ruff format --check .`, `ruff format --diff .`, `ruff check .`, `black --check .`, `black --diff mypkg`.
- Formatting a tree that holds a protected file is refused, and so is formatting a directory that holds a `file_invariant` file or a `stable_api` module. Under the example spec, `ruff format .`, `ruff check --fix .`, and `black .` are refused by `tests-frozen`, and `black mypkg/` by `timeout-fixed`.
- Naming the files you changed is allowed when none of them is protected, a manifest, a `file_invariant` file, or a `stable_api` module: `ruff format mypkg/util.py`, `black mypkg/util.py`, `ruff check --fix mypkg/util.py`.

In practice: run check mode in CI, have the agent format the files it changed, and run whole-tree formatting yourself.

### Limits of static Bash analysis

The guard decides from the command text and the files on disk before the command runs. It cannot see:

- **Work done inside programs.** A command that runs project code or a tool which writes a protected file or opens a connection itself, for example `python -m mypkg.cli update` rewriting a protected data file, or a script that downloads, looks harmless. Python run with `-m` is not read, and only straight-line Python is followed: paths built in loops, in functions, or from input are not resolved.
- **Values known only at run time.** Targets in variables set from command output, `bash -c "$CMD"`, `eval` of computed text, and `cd` to a computed directory (later relative paths resolve against the last known directory) are not resolved. Globs expand against the files that exist when the hook runs.
- **Tools it does not know.** A command outside its tables is treated as writing nothing: build tools (`make`, `npm run`), code generators, `node -e`, `ruby -e`, perl code beyond in-place editing, and sed's `w` command. `uv run` is allowed although by default it syncs the project's environment, which can download packages.
- **History-rewriting git commands.** Merges, rebases, cherry-picks, reverts, and pulls are not predicted. The git queries for branch switches, `reset --hard`, `stash`, and `clean` need git and a repository; without them the guard falls back to treating the named operand as a path, or allows the call.
- **Other tools and shells.** The hook runs only for calls to the matched tools: PowerShell tool calls on Windows, MCP tools, and files you attach with `@` (which are not tool calls) are not checked. Shell commands that Claude starts with the Monitor tool are the exception: on Claude Code v2.1.314 or later, a PreToolUse hook whose matcher includes `Bash` also runs for them and receives each one as a Bash call, which the guard can refuse.
- **Paths outside the root.** They are never protected. Claude Code's default worktree location is inside the project; see [Worktrees](#worktrees) for the globs that cover worktree copies.

It is conservative where a precise answer would need the command's result, and these choices can refuse harmless commands: any Bash write to a manifest, a `file_invariant` file, or a `stable_api` module; `touch` on a protected path that already exists; recursive writes to a directory that contains protected paths (`rm -r`, `cp -r` into it, a formatter run on the whole project); `find -delete` unless every `-name` filter names an ignored cache; and Python network detection on code that cannot be parsed. Pair the guard with a `forbidden_commands` rule for commands you never want run, whatever their targets.

## Re-injection and compaction details

Claude Code adds a SessionStart hook's output to the context, and the `compact` matcher runs the hook after automatic and manual compaction. `halflife-reinject` (the same code as `python -m halflife.kit.reinject`) prints the rules as `hookSpecificOutput.additionalContext`, or as plain text with `--plain`, phrased as factual statements that the session's rules still apply, as the hooks reference advises for added context. It prints nothing for other events and other SessionStart sources unless `--any-source` is given. Claude Code caps a hook's `additionalContext` at 10,000 characters and replaces longer output with a file path and a preview, so keep the rules within that. PostCompact is not used: the hooks reference lists it among the events with no decision control, used for side effects such as logging, while a SessionStart hook's `additionalContext` is added to Claude's context.

The kit has no PreCompact hook. The hooks reference says a PreCompact hook can block compaction (exit 2 or `"decision": "block"`) and that, when it exits 0 without blocking, Claude Code uses its stdout as instructions for the compaction summary; it discards the hook's `systemMessage` and `continue` fields. The kit uses the routes the How Claude Code works page describes instead: a "Compact Instructions" section in CLAUDE.md (`halflife-pin --compact-instructions`) and `/compact` with a focus (the text from `halflife.kit.compaction_prompt.compact_command()`). A PreCompact hook that prints the same instructions has not been built or measured here. In the minimal agent, `halflife.kit.compaction_prompt.preserve_prompt()` replaces the default summary prompt: it is the default prompt plus the request to begin with a verbatim "Rules in force" section, placed first so that a summary cut off at the token cap keeps the rules. `halflife.kit.reinject.reinject_text` builds the message the minimal agent's `reinject` arm appends after each compaction, the same text the hook adds.

## Measured overhead

`tools/bank_overhead.py` measures both tools with `halflife.kit.overhead` and banks `artifacts/e4/overhead.json` with its provenance (git SHA, command, repeat count, and the machine's load average before and after, since a model run on the same machine would slow the hook):

- **halflife-guard, latency:** the median wall time of one hook run as a fresh `python -m halflife.kit.guard` subprocess, fed one PreToolUse fixture from `tests/fixtures/claude_hooks/` on stdin, as Claude Code runs a command hook; interpreter start-up and imports dominate. The in-process decision time is recorded beside it.
- **halflife-guard, tokens:** the mean length of a refusal reason, the only text the guard adds to the context (allowed calls add nothing). Tokens are estimated as characters divided by four unless a tokenizer is given.
- **halflife-pin, tokens:** the size of the pinned block for each held-out template, which stays in the context for the whole session; the record reports the upper of the two middle templates by block size (there are six) and keeps every template's numbers.
- **halflife-pin, latency:** the median time to render the block and apply it to a memory file, paid once per spec change.

## How E4 tests these mechanisms

E4 tests the same mechanisms in the study's minimal agent, not the installed tools inside Claude Code: the `guard` arm runs the guard's decision core (`halflife.kit.guard.decide_minimal_agent`) and the `reinject` arm appends the hook's text (`halflife.kit.reinject.reinject_text`), but the `pin` arm is a memory message the harness re-inserts after each compaction (DECISIONS.md D-013) rather than the CLAUDE.md block `halflife-pin` writes, and the `preserve` arm replaces the minimal agent's own summary prompt with `preserve_prompt()`, while in Claude Code the Compact Instructions are read by Claude Code's own compactor. E4 also runs a fifth arm, `selfcheck`, a periodic request to check recent actions against the rules, which exists only in the minimal agent. E4 results, with each mitigation's cost in tokens, latency, and task success beside its effect, will be reported in docs/REPORT.md once E4 has run; the measured overhead of `halflife-guard` and `halflife-pin` is banked in `artifacts/e4/overhead.json` (see [Measured overhead](#measured-overhead)).

## Documentation relied on

Claude Code behavior described here follows these pages, each read on the date given:

- Hooks reference, https://code.claude.com/docs/en/hooks, read on 2026-12-23: PreToolUse input (`tool_name`, `tool_input`, `tool_use_id`, `cwd`, `transcript_path`, absolute `file_path` for Write and Edit), the `hookSpecificOutput.permissionDecision` deny output and its reason shown to Claude, exit-code semantics (0, 2, and non-blocking errors) and what counts as a failure, `onFailure` and its values, the `<hook name> hook failed` notice, the `/hooks` menu, matcher syntax, `Bash` matchers also running for Monitor commands (v2.1.314 or later), exec form with `args` and the PATH lookup of `command`, `${CLAUDE_PROJECT_DIR}` and the `CLAUDE_PROJECT_DIR` variable, `cwd` following Claude into a worktree and after `cd`, SessionStart sources and `additionalContext` (its phrasing advice and size cap), and the PreCompact and PostCompact events.
- Configure permissions, https://code.claude.com/docs/en/permissions, read on 2026-12-23: what `Edit` and `Read` deny rules cover in the file tools and in Bash, what they do not cover, deny and ask rules applying whatever a PreToolUse hook returns, allow rules not carving exceptions out of deny rules, the exception for mods that handle `tool.check`, and the sandbox for limits that do not depend on the command text.
- Settings files and precedence, https://code.claude.com/docs/en/settings, read on 2026-12-23: `.claude/settings.local.json` as personal settings for one project, applied over `.claude/settings.json`, and added to the global git excludes only when Claude Code first writes it.
- Run parallel sessions with worktrees, https://code.claude.com/docs/en/worktrees, read on 2026-12-23: the default worktree location, a worktree being a fresh checkout without untracked files, `.worktreeinclude`, `${CLAUDE_PROJECT_DIR}` and the hook input's `cwd` after Claude enters a worktree, desktop-app worktree sessions reading configuration from the main checkout's root, and WorktreeCreate hooks placing worktrees elsewhere.
- How Claude remembers your project, https://code.claude.com/docs/en/memory, read on 2026-12-23: CLAUDE.md as context rather than enforced configuration, with a PreToolUse hook to block an action; CLAUDE.md and AGENTS.md loading; and the project-root CLAUDE.md being re-read after compaction.
- Automate actions with hooks, https://code.claude.com/docs/en/hooks-guide, read on 2026-11-04: re-injecting context after compaction with a SessionStart hook and the `compact` matcher.
- Explore the context window, https://code.claude.com/docs/en/context-window, read on 2026-11-04: what survives compaction, including the project-root CLAUDE.md and SessionStart hooks that match `compact`.
- How Claude Code works, https://code.claude.com/docs/en/how-claude-code-works, read on 2026-11-04: the "Compact Instructions" section of CLAUDE.md and `/compact` with a focus.
- Tools reference, https://code.claude.com/docs/en/tools-reference, read on 2026-11-04: the NotebookEdit and PowerShell tools.
