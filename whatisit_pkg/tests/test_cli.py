"""Tests for whatisit.cli argument parsing and dispatch.

These cover cases that were REAL bugs found by typing realistic requests:
  - unquoted natural language must not be swallowed by argparse subparsers
    ("look at queued tasks in slurm" once died with "invalid choice: slurm")
  - request text containing flag-like tokens ("find files -name test") must
    survive untouched
  - a subcommand only counts as one when it is the FIRST token
  - --quiet must still run the safety check and refuse a DANGER command

None of this starts a server or touches the network: engine.generate is
monkeypatched wherever cmd_query would otherwise call into it.
"""
import os
import select
import shutil
import signal
import time
from types import SimpleNamespace

import pytest

from whatisit import cli

# ------------------------------------------------------------------ QueryArgs

class TestQueryArgsHandParsing:
    def test_unflagged_natural_language_is_not_eaten(self):
        # This exact sentence used to die on argparse subparsers with
        # "invalid choice: 'slurm'" because "slurm" is not a subcommand but
        # looked like trailing positional noise to argparse.
        args = cli.QueryArgs(["look", "at", "queued", "tasks", "in", "slurm"])
        assert args.words == ["look", "at", "queued", "tasks", "in", "slurm"]
        assert args.num == 1
        assert args.execute is False

    def test_request_with_flag_like_text_survives(self):
        args = cli.QueryArgs(["find", "files", "-name", "test"])
        assert args.words == ["find", "files", "-name", "test"]

    def test_double_dash_separator_ends_flag_parsing(self):
        args = cli.QueryArgs(["--", "-n", "3", "do", "the", "thing"])
        assert args.words == ["-n", "3", "do", "the", "thing"]

    def test_dash_n_space_3_form(self):
        args = cli.QueryArgs(["-n", "3", "compress", "this", "folder"])
        assert args.num == 3
        assert args.words == ["compress", "this", "folder"]

    def test_dash_n3_glued_form(self):
        args = cli.QueryArgs(["-n3", "compress", "this", "folder"])
        assert args.num == 3
        assert args.words == ["compress", "this", "folder"]

    @pytest.mark.parametrize("argv, attr, expected", [
        (["--num=3", "list", "files"], "num", 3),
        (["-n=3", "list", "files"], "num", 3),
        (["--port=8080", "list", "files"], "port", 8080),
        (["--threads=2", "list", "files"], "threads", 2),
        (["--ctx-size=4096", "list", "files"], "ctx_size", 4096),
        (["--idle-timeout=300", "list", "files"], "idle_timeout", 300),
        (["--model=/tmp/m.gguf", "list", "files"], "model", "/tmp/m.gguf"),
    ])
    def test_flag_equals_value_form(self, argv, attr, expected):
        # Issue #69: `--num=3` used to die with "unknown flag --num=3".
        args = cli.QueryArgs(argv)
        assert getattr(args, attr) == expected
        assert args.words == ["list", "files"]

    def test_flag_equals_value_matches_the_space_form(self):
        a = cli.QueryArgs(["-e", "--num=3", "--port=8080", "list", "files"])
        b = cli.QueryArgs(["-e", "--num", "3", "--port", "8080", "list", "files"])
        assert vars(a) == vars(b)

    def test_flag_equals_value_keeps_a_later_equals_sign(self):
        # Only the first `=` separates the name from the value.
        args = cli.QueryArgs(["--model=/tmp/a=b.gguf", "list", "files"])
        assert args.model == "/tmp/a=b.gguf"

    def test_flag_equals_value_does_not_eat_the_next_word(self):
        args = cli.QueryArgs(["--num=3", "5", "largest", "files"])
        assert args.num == 3
        assert args.words == ["5", "largest", "files"]

    @pytest.mark.parametrize("argv, message", [
        (["--num=", "list", "files"], "--num needs a number"),
        (["-n=", "list", "files"], "-n needs a number"),
        (["--port=", "list", "files"], "--port needs a value"),
        (["--model="], "--model needs a value"),
    ])
    def test_flag_equals_empty_value_raises(self, argv, message):
        with pytest.raises(ValueError, match=message):
            cli.QueryArgs(argv)

    def test_flag_equals_value_is_still_range_checked(self):
        with pytest.raises(ValueError, match="--port must be 1..65535"):
            cli.QueryArgs(["--port=70000", "list", "files"])

    @pytest.mark.parametrize("argv", [["--execute=1", "list", "files"],
                                      ["-q=yes", "list", "files"],
                                      ["--nope=3", "list", "files"]])
    def test_equals_on_a_flag_without_a_value_is_unknown(self, argv):
        with pytest.raises(ValueError, match="unknown flag"):
            cli.QueryArgs(argv)

    def test_flag_equals_value_is_flagged_when_stray(self):
        args = cli.QueryArgs(["list", "files", "--num=3"])
        assert args.num == 1
        assert args.stray_flags == ["--num=3"]

    def test_leading_flags_before_request_are_all_consumed(self):
        args = cli.QueryArgs(["-e", "-q", "-t", "count", "lines"])
        assert args.execute is True
        assert args.quiet is True
        assert args.timing is True
        assert args.words == ["count", "lines"]

    def test_oneshot_flag(self):
        args = cli.QueryArgs(["--oneshot", "do", "a", "thing"])
        assert args.oneshot is True
        assert args.words == ["do", "a", "thing"]

    def test_missing_n_argument_raises(self):
        with pytest.raises(ValueError):
            cli.QueryArgs(["-n"])

    @pytest.mark.parametrize("argv", [["-VV"], ["--version=x"],
                                      ["-e", "--nope", "list", "files"]])
    def test_unknown_leading_flag_raises(self, argv):
        # Issue #65: a typo'd flag used to become the start of the request.
        with pytest.raises(ValueError, match="unknown flag"):
            cli.QueryArgs(argv)

    def test_double_dash_allows_request_starting_with_a_dash(self):
        args = cli.QueryArgs(["--", "-rf", "meaning"])
        assert args.words == ["-rf", "meaning"]

    def test_no_flags_at_all(self):
        args = cli.QueryArgs(["show", "disk", "usage"])
        assert args.words == ["show", "disk", "usage"]
        assert args.num == 1

    def test_empty_argv(self):
        args = cli.QueryArgs([])
        assert args.words == []


# ------------------------------------------------------------------- routing

class TestSubcommandRoutingIsFirstTokenOnly:
    def test_subcommand_as_first_token_routes_to_subparser(self, monkeypatch):
        called = {}

        def fake_cmd_config(args, cfg):
            called["hit"] = True
            return 0

        monkeypatch.setattr(cli, "cmd_config", fake_cmd_config)
        # rebuild parser mapping so "config" dispatches to our stub
        parser = cli.build_parser()
        monkeypatch.setattr(cli, "build_parser", lambda: parser)
        rc = cli.main(["config"])
        assert rc == 0
        assert called.get("hit") is True

    def test_subcommand_word_buried_in_sentence_is_not_routed(self, monkeypatch):
        # "whatisit show me the git config" must stay a plain-English question,
        # not be treated as the `config` subcommand, because "config" is not
        # the first token.
        captured = {}

        def fake_generate(prompt, cfg, n=1, force_oneshot=False, quiet=False,
                          for_execution=False):
            captured["prompt"] = prompt
            return (["git config --list"], 0.01, "server")

        monkeypatch.setattr(cli.engine, "generate", fake_generate)
        rc = cli.main(["show", "me", "the", "git", "config"])
        assert rc == 0
        assert captured["prompt"] == "show me the git config"

    @pytest.mark.parametrize("argv", [["--version"], ["-V"], ["-q", "--version"],
                                      ["-n", "2", "-V"], ["-V", "-n"], ["-e", "-V", "foo"]])
    def test_version_flag_prints_version_without_generating(self, monkeypatch, capsys, argv):
        monkeypatch.setattr(cli.engine, "generate",
                            lambda *a, **k: pytest.fail("sent to the model"))
        assert cli.main(argv) == 0
        assert capsys.readouterr().out == f"whatisit {cli.__version__}\n"

    @pytest.mark.parametrize("argv", [["-e", "-h"], ["-e", "--help"]])
    def test_help_after_a_leading_flag_prints_help(self, monkeypatch, capsys, argv):
        monkeypatch.setattr(cli.engine, "generate",
                            lambda *a, **k: pytest.fail("sent to the model"))
        monkeypatch.setattr(cli.cfg_mod, "load_config", lambda: pytest.fail("read config"))
        monkeypatch.setattr(cli.cfg_mod, "migrate_legacy_dirs",
                            lambda **k: pytest.fail("moved dirs"))
        assert cli.main(argv) == 0
        assert "usage: whatisit" in cli._ANSI_RE.sub("", capsys.readouterr().out)

    @pytest.mark.parametrize("flag", ["-VV", "--version=x"])
    def test_unknown_leading_flag_exits_2_without_generating(self, monkeypatch,
                                                             capsys, flag):
        monkeypatch.setattr(cli.engine, "generate",
                            lambda *a, **k: pytest.fail("sent to the model"))
        assert cli.main([flag]) == 2
        cap = capsys.readouterr()
        assert cap.out == ""
        assert cap.err == (f"whatisit: unknown flag {flag} "
                           "(use -- to start the request with a dash)\n")

    def test_version_does_not_read_config(self, monkeypatch, capsys):
        monkeypatch.setattr(cli.cfg_mod, "load_config", lambda: pytest.fail("read config"))
        monkeypatch.setattr(cli.cfg_mod, "migrate_legacy_dirs",
                            lambda **k: pytest.fail("moved dirs"))
        assert cli.main(["--version"]) == 0

    def test_help_lists_version(self):
        assert "-V, --version" in cli._ANSI_RE.sub("", cli.build_parser().format_help())

    def test_version_word_later_in_a_request_stays_a_request(self, monkeypatch):
        seen = {}

        def fake_generate(prompt, cfg, **kw):
            seen["prompt"] = prompt
            return (["python --version"], 0.01, "server")

        monkeypatch.setattr(cli.engine, "generate", fake_generate)
        assert cli.main(["show", "python", "--version"]) == 0
        assert seen["prompt"] == "show python --version"

    def test_setup_doctor_stop_are_recognized_subcommands(self):
        assert cli.SUBCOMMANDS == {"setup", "doctor", "stop", "config", "shell-init"}


# --------------------------------------------------------------- cmd_query

class TestCmdQueryQuietDangerRefusal:
    def test_quiet_stdout_carries_only_the_command(self, monkeypatch, capsys):
        """`eval "$(whatisit -q ...)"` runs whatever lands on stdout."""
        monkeypatch.setattr(
            cli.engine, "generate",
            lambda prompt, cfg, n=1, force_oneshot=False, quiet=False, for_execution=False:
                (["chmod 777 ./build"], 0.01, "server"))
        rc = cli.main(["-q", "fix", "permissions"])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.out == "chmod 777 ./build\n"
        assert "caution" in cap.err

    def test_quiet_refuses_danger_command_exit_6(self, monkeypatch, capsys):
        monkeypatch.setattr(
            cli.engine, "generate",
            lambda prompt, cfg, n=1, force_oneshot=False, quiet=False, for_execution=False:
                (["rm -rf /"], 0.01, "server"))
        rc = cli.main(["-q", "delete", "everything"])
        assert rc == 6
        out = capsys.readouterr()
        # stdout must stay bare even when refusing -- nothing should be
        # emitted there that a $(...) capture could pick up and run.
        assert out.out == ""

    def test_quiet_prints_bare_command_on_success(self, monkeypatch, capsys):
        captured = {}

        def fake_generate(prompt, cfg, n=1, force_oneshot=False, quiet=False,
                          for_execution=False):
            captured["for_execution"] = for_execution
            return (["ls -la"], 0.01, "server")

        monkeypatch.setattr(cli.engine, "generate", fake_generate)
        rc = cli.main(["-q", "list", "files"])
        assert rc == 0
        assert captured["for_execution"] is True
        out = capsys.readouterr()
        assert out.out.strip() == "ls -la"

    def test_execute_marks_generation_as_execution_intended(self, monkeypatch):
        captured = {}

        def fake_generate(prompt, cfg, n=1, force_oneshot=False, quiet=False,
                          for_execution=False):
            captured["for_execution"] = for_execution
            return (["ls -la"], 0.01, "server")

        monkeypatch.setattr(cli.engine, "generate", fake_generate)
        monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
        # -e is refused outright on Windows (exit 7) before the no-tty
        # confirmation path (exit 6) is reached, so pin the platform.
        monkeypatch.setattr(cli, "_is_windows", lambda: False)
        assert cli.main(["-e", "list", "files"]) == 6
        assert captured["for_execution"] is True

    def test_execute_refuses_a_danger_command_and_never_runs_it(
            self, monkeypatch, capsys):
        # Inverting `if danger:` used to leave the whole suite green. Everything
        # downstream is set up to say yes, so only the refusal stops the run.
        ran = []
        monkeypatch.setattr(cli, "_is_windows", lambda: False)
        monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr("builtins.input", lambda *a: "y")
        monkeypatch.setattr(cli.subprocess, "run",
                            lambda argv, **kw: (ran.append(argv),
                                                SimpleNamespace(returncode=0))[1])
        monkeypatch.setattr(
            cli.engine, "generate",
            lambda prompt, cfg, n=1, force_oneshot=False, quiet=False, for_execution=False:
                (["rm -rf /"], 0.01, "server"))
        assert cli.main(["-e", "-y", "delete", "everything"]) == 6
        assert ran == []
        assert "DANGER" in capsys.readouterr().err

    def test_no_model_found_reports_and_exits_3(self, monkeypatch):
        def raise_not_found(prompt, cfg, n=1, force_oneshot=False, quiet=False,
                            for_execution=False):
            raise FileNotFoundError("no model found -- run `whatisit setup`")
        monkeypatch.setattr(cli.engine, "generate", raise_not_found)
        rc = cli.main(["do", "something"])
        assert rc == 3

    def test_empty_request_after_flags_only(self):
        rc = cli.main(["-q"])
        assert rc == 0  # falls through to help, per main()'s "no words" branch

    def test_refuse_execute_in_windows(self, monkeypatch, capsys):
        # Patch the helper, not os.name: setting os.name="nt" on Linux makes
        # Path.home() (via load_config in main) raise RuntimeError.
        monkeypatch.setattr(cli, "_is_windows", lambda: True)
        monkeypatch.setattr(
            cli.engine, "generate",
            lambda prompt, cfg, n=1, force_oneshot=False, quiet=False, for_execution=False:
                (["ls -la"], 0.01, "server"))
        rc = cli.main(["-e", "list", "files"])
        assert rc == 7
        assert "disabled" in capsys.readouterr().err

    def test_execute_is_not_refused_off_windows(self, monkeypatch, capsys):
        # Without this, a _is_windows() stuck at True would pass the test above
        # and silently disable -e everywhere.
        monkeypatch.setattr(cli, "_is_windows", lambda: False)
        monkeypatch.setattr(
            cli.engine, "generate",
            lambda prompt, cfg, n=1, force_oneshot=False, quiet=False, for_execution=False:
                (["ls -la"], 0.01, "server"))
        rc = cli.main(["-e", "list", "files"])
        assert rc != 7
        assert "disabled" not in capsys.readouterr().err

# -------------------------------------------------------------------- stop

class TestCmdStop:
    @pytest.mark.parametrize("verdict,rc,needle,stream", [
        (True,  0, "server stopped",    "out"),
        (False, 0, "no server running", "out"),
        (None,  1, "left it alone",     "err"),
    ])
    def test_reports_each_outcome(self, monkeypatch, capsys, verdict, rc,
                                  needle, stream):
        # None is the case the tri-state exists for: something is running on
        # the recorded pid and we declined to touch it. Saying "no server
        # running" there is the opposite of the truth.
        monkeypatch.setattr(cli.engine, "stop_server", lambda: verdict)
        assert cli.main(["stop"]) == rc
        cap = capsys.readouterr()
        assert needle in (cap.out if stream == "out" else cap.err)


# ------------------------------------------------------------------ parser

class TestShellInit:
    @pytest.mark.parametrize("shell", ["zsh", "bash"])
    def test_emits_a_function_that_calls_the_binary(self, capsys, shell):
        assert cli.main(["shell-init", "--shell", shell]) == 0
        body = capsys.readouterr().out
        assert body.startswith("whatisit()")
        assert "command whatisit -q --" in body

    @pytest.mark.parametrize("shell", ["zsh", "bash"])
    def test_subcommands_and_flags_pass_through(self, capsys, shell):
        cli.main(["shell-init", "--shell", shell])
        body = capsys.readouterr().out.splitlines()
        line = next(ln for ln in body if 'command whatisit "$@"' in ln)
        assert set(line.split(")")[0].strip().split("|")) >= cli.SUBCOMMANDS | {"-*"}

    @pytest.mark.skipif(shutil.which("zsh") is None, reason="needs zsh")
    def test_zsh_function_keeps_backslashes_in_the_edit_buffer(self, tmp_path, capsys):
        # `whatisit remove pyc` must leave the exact command in zsh's edit
        # buffer, backslash and all, and must not run it (#77). Only a live zle
        # can show the buffer, so drive an interactive zsh through a pty and
        # read $BUFFER from a widget instead of trusting the emitted flags.
        if os.name != "posix":
            pytest.skip("needs a pty")
        pty = pytest.importorskip("pty")
        cmd = r'find . -name "*.pyc" -exec rm {} \;'
        fake = tmp_path / "whatisit"
        fake.write_text("#!/bin/sh\ncat <<'EOF'\n" + cmd + "\nEOF\n")
        fake.chmod(0o755)
        assert cli.main(["shell-init", "--shell", "zsh"]) == 0
        body = capsys.readouterr().out
        capture = tmp_path / "buffer"
        (tmp_path / ".zshrc").write_text(
            "PS1='WIT> '\n"
            # A relocated zsh keeps its modules outside the compiled-in path.
            "[[ -n ${ZSH_MODULE_PATH:-} ]] && module_path=($ZSH_MODULE_PATH $module_path)\n"
            + body +
            "\n_capture_buffer() {\n"
            '  printf \'%s\' "$BUFFER" > "$WIT_CAPTURE"\n'
            "  zle -I\n"
            "}\n"
            "zle -N _capture_buffer\n"
            "bindkey '^X^B' _capture_buffer\n")
        env = {**os.environ, "ZDOTDIR": str(tmp_path), "TERM": "xterm",
               "WIT_CAPTURE": str(capture),
               "PATH": f"{tmp_path}:{os.environ['PATH']}"}
        pid, fd = pty.fork()
        if pid == 0:  # child: become the interactive zsh under test
            os.execve(shutil.which("zsh"), ["zsh", "-i"], env)
            os._exit(127)

        prompts = [0]

        def read_prompts(count, timeout=10.0):
            deadline = time.time() + timeout
            while prompts[0] < count and time.time() < deadline:
                ready, _, _ = select.select([fd], [], [], 0.1)
                if ready:
                    prompts[0] += os.read(fd, 4096).count(b"WIT> ")
            assert prompts[0] >= count, "saw %d prompts" % prompts[0]

        try:
            read_prompts(1)
            os.write(fd, b"whatisit remove pyc\n")
            read_prompts(2)            # the new prompt already shows the prefill
            os.write(fd, b"\x18\x02")  # run the capture widget
            deadline = time.time() + 10.0
            while not capture.exists() and time.time() < deadline:
                time.sleep(0.05)
            assert capture.read_text() == cmd
        finally:
            try:
                os.write(fd, b"\x03")   # abort the prefilled line; never run it
                os.write(fd, b"exit\n")
            except OSError:
                pass
            os.close(fd)
            deadline = time.time() + 10.0
            while time.time() < deadline:
                try:
                    if os.waitpid(pid, os.WNOHANG)[0]:
                        break
                except ChildProcessError:
                    break
                time.sleep(0.1)
            else:
                try:
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                except OSError:
                    pass

    def test_detects_the_shell_from_the_environment(self, monkeypatch, capsys):
        monkeypatch.setenv("SHELL", "/usr/local/bin/zsh")
        assert cli.main(["shell-init"]) == 0
        assert "print -rz" in capsys.readouterr().out

    @pytest.mark.parametrize("argv", [["shell-init", "--shell", "fish"], ["shell-init"]])
    def test_unknown_shell_prints_nothing_to_eval(self, monkeypatch, capsys, argv):
        monkeypatch.setenv("SHELL", "/bin/tcsh")
        assert cli.main(argv) == 0
        cap = capsys.readouterr()
        assert cap.out == "" and "no shell integration" in cap.err


class TestBuildParser:
    def test_help_flag_does_not_crash(self):
        parser = cli.build_parser()
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["-h"])
        assert exc.value.code == 0

    def test_config_subparser_accepts_set(self):
        parser = cli.build_parser()
        args = parser.parse_args(["config", "--set", "threads=2"])
        assert args.sub == "config"
        assert args.set == ["threads=2"]

    def test_setup_subparser_flags(self):
        parser = cli.build_parser()
        args = parser.parse_args(["setup", "--model", "/tmp/m.gguf", "--copy"])
        assert args.model == "/tmp/m.gguf"
        assert args.copy is True


def test_trailing_flag_is_part_of_the_request_but_is_flagged():
    """`whatisit list files -e` sends "-e" to the model. That is deliberate
    (see QueryArgs) but silent, so it must at least be reported."""
    a = cli.QueryArgs(["list", "files", "-e"])
    assert a.execute is False
    assert a.words == ["list", "files", "-e"]
    assert a.stray_flags == ["-e"]


def test_leading_flag_still_acts_as_a_flag():
    a = cli.QueryArgs(["-e", "list", "files"])
    assert a.execute is True
    assert a.words == ["list", "files"]
    assert a.stray_flags == []


def test_double_dash_ends_flags_and_silences_the_note():
    """`--` means the user meant it literally, so no note."""
    a = cli.QueryArgs(["list", "files", "--", "-e"])
    assert a.words == ["list", "files", "-e"]
    assert a.stray_flags == []


def test_flag_shaped_words_that_are_not_our_flags_are_left_alone():
    """`find files -name test` must not warn: -name is not one of our flags."""
    a = cli.QueryArgs(["find", "files", "-name", "test"])
    assert a.words == ["find", "files", "-name", "test"]
    assert a.stray_flags == []


def test_subcommand_word_inside_a_question_stays_a_question():
    a = cli.QueryArgs(["how", "do", "I", "stop", "a", "stuck", "process"])
    assert a.words[0] == "how"
    assert a.stray_flags == []


class TestRemoteCli:
    def _isolate(self, monkeypatch, tmp_path):
        monkeypatch.setenv("WHATISIT_CONFIG_DIR", str(tmp_path / "cfg"))
        monkeypatch.setenv("WHATISIT_DATA_DIR", str(tmp_path / "data"))
        for suff in ("OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_API_KEY"):
            for pref in ("WHATISIT_", "NL2SH_"):
                monkeypatch.delenv(pref + suff, raising=False)

    def test_config_redacts_api_key(self, monkeypatch, tmp_path, capsys):
        self._isolate(monkeypatch, tmp_path)
        rc = cli.main(["config", "--set",
                       "openai_base_url=http://h/v1",
                       "openai_api_key=sk-secret"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "sk-secret" not in out
        assert "********" in out

    def test_doctor_fails_without_model(self, monkeypatch, tmp_path, capsys):
        self._isolate(monkeypatch, tmp_path)
        monkeypatch.setattr(cli.engine, "list_remote_models", lambda remote: [])
        rc = cli.main(["config", "--set", "openai_base_url=http://h/v1"])
        assert rc == 0
        rc = cli.main(["doctor"])
        out = capsys.readouterr().out
        assert rc == 1
        assert "Not ready" in out
        assert "not set" in out

    def test_query_warns_on_stderr_only(self, monkeypatch, tmp_path, capsys):
        self._isolate(monkeypatch, tmp_path)
        monkeypatch.setenv("WHATISIT_OPENAI_BASE_URL", "http://192.0.2.8/v1")
        monkeypatch.setenv("WHATISIT_OPENAI_MODEL", "m")

        def fake_generate(prompt, cfg, n=1, force_oneshot=False, quiet=False,
                          for_execution=False):
            return (["ls"], 0.01, "remote")

        monkeypatch.setattr(cli.engine, "generate", fake_generate)
        rc = cli.main(["-q", "list", "files"])
        captured = capsys.readouterr()
        assert rc == 0
        assert captured.out.strip() == "ls"
        assert "leaves this machine" in captured.err


# --------------------------------------------------------------- QueryArgs extras

def test_port_threads_model_flags_parse():
    a = cli.QueryArgs(["--port", "9000", "--threads", "8", "--model",
                       "/models/3b.gguf", "list", "files"])
    assert a.port == 9000
    assert a.threads == 8
    assert a.model == "/models/3b.gguf"
    assert a.words == ["list", "files"]


def test_ctx_size_flag_parse():
    a = cli.QueryArgs(["--ctx-size", "4096", "list", "files"])
    assert a.ctx_size == 4096
    assert a.words == ["list", "files"]


def test_no_host_context_and_no_grammar_flags():
    a = cli.QueryArgs(["--no-host-context", "--no-grammar", "list", "files"])
    assert a.host_context is False
    assert a.grammar is False
    assert a.words == ["list", "files"]


def test_flag_needs_value_raises():
    with pytest.raises(ValueError):
        cli.QueryArgs(["--port"])
    with pytest.raises(ValueError):
        cli.QueryArgs(["--threads"])
    with pytest.raises(ValueError):
        cli.QueryArgs(["--model"])


def test_debug_flag_is_set():
    a = cli.QueryArgs(["--debug", "list", "files"])
    assert a.debug is True
    assert a.words == ["list", "files"]


def test_yes_flag_and_enable_overrides_parse():
    a = cli.QueryArgs(["-y", "--host-context", "--grammar", "list", "files"])
    assert a.yes is True
    assert a.host_context is True
    assert a.grammar is True
    assert a.words == ["list", "files"]


def test_enable_and_disable_host_context_are_mutually_consistent():
    a = cli.QueryArgs(["--host-context", "list", "files"])
    assert a.host_context is True
    b = cli.QueryArgs(["--no-host-context", "list", "files"])
    assert b.host_context is False


def test_port_range_is_validated():
    with pytest.raises(ValueError, match="1\\.\\.65535"):
        cli.QueryArgs(["--port", "0", "list", "files"])
    with pytest.raises(ValueError, match="1\\.\\.65535"):
        cli.QueryArgs(["--port", "70000", "list", "files"])
    assert cli.QueryArgs(["--port", "65535", "list", "files"]).port == 65535


def test_ctx_size_and_threads_ranges_are_validated():
    with pytest.raises(ValueError, match="> 0"):
        cli.QueryArgs(["--ctx-size", "0", "list", "files"])
    with pytest.raises(ValueError, match="> 0"):
        cli.QueryArgs(["--ctx-size", "-1", "list", "files"])
    with pytest.raises(ValueError, match=">= 0"):
        cli.QueryArgs(["--threads", "-1", "list", "files"])


def test_value_taking_query_flags_are_flagged_when_stray():
    a = cli.QueryArgs(["list", "files", "--port", "9000"])
    assert a.port is None
    assert a.stray_flags == ["--port"]
    b = cli.QueryArgs(["list", "files", "--ctx-size", "4096"])
    assert b.stray_flags == ["--ctx-size"]


# --------------------------------------------------------------- cmd_query wiring

class TestQueryFlagsApply:
    def _isolate(self, monkeypatch, tmp_path):
        monkeypatch.setenv("WHATISIT_CONFIG_DIR", str(tmp_path / "cfg"))
        monkeypatch.setenv("WHATISIT_DATA_DIR", str(tmp_path / "data"))

    def test_port_thread_model_overrides_config(self, monkeypatch, tmp_path, capsys):
        self._isolate(monkeypatch, tmp_path)
        seen = {}
        def fake_generate(prompt, cfg, n=1, force_oneshot=False, quiet=False,
                          for_execution=False):
            seen["cfg"] = dict(cfg)
            return (["ls -la"], 0.01, "server")
        monkeypatch.setattr(cli.engine, "generate", fake_generate)
        rc = cli.main(["--port", "9100", "--threads", "2",
                       "--model", "/m.gguf", "list", "files"])
        assert rc == 0
        assert seen["cfg"]["server_port"] == 9100
        assert seen["cfg"]["threads"] == 2
        assert os.environ["WHATISIT_MODEL"] == "/m.gguf"

    def test_no_grammar_disables_grammar(self, monkeypatch, tmp_path):
        self._isolate(monkeypatch, tmp_path)
        seen = {}
        def fake_generate(prompt, cfg, n=1, force_oneshot=False, quiet=False,
                          for_execution=False):
            seen["cfg"] = dict(cfg)
            return (["ls"], 0.01, "server")
        monkeypatch.setattr(cli.engine, "generate", fake_generate)
        rc = cli.main(["--no-grammar", "list", "files"])
        assert rc == 0
        assert seen["cfg"]["use_grammar"] is False

    def test_debug_emits_prompt_to_stderr(self, monkeypatch, tmp_path, capsys):
        self._isolate(monkeypatch, tmp_path)
        # Only assert the debug output, not actual execution.
        monkeypatch.setattr(cli.engine, "generate",
                            lambda *a, **k: (["ls"], 0.01, "server"))
        monkeypatch.setattr(cli.engine.hostctx, "build",
                            lambda p, enabled=True, cwd=None: ("SYS", p))
        rc = cli.main(["--debug", "list", "files"])
        assert rc == 0
        err = capsys.readouterr().err
        assert "--debug" in err
        assert "list files" in err

    def test_debug_shows_grammar_when_available(self, monkeypatch, tmp_path, capsys):
        self._isolate(monkeypatch, tmp_path)
        cli.main(["config", "--set", "host_context=true"])
        capsys.readouterr()
        monkeypatch.setattr(cli.engine, "generate",
                            lambda *a, **k: (["ls"], 0.01, "server"))
        monkeypatch.setattr(cli.engine.hostctx, "build",
                            lambda p, enabled=True, cwd=None: ("SYS", p))
        monkeypatch.setattr(cli.engine.hostctx, "stable_facts",
                            lambda *a, **k: {"pkg": "pacman"})
        # grammar_for_pkg may not exist (PR A vs PR B); if so, create a stub
        # so the debug path can derive a grammar through the hasattr guard.
        # raising=False restores the original after the test either way.
        monkeypatch.setattr(cli.engine.hostctx, "grammar_for_pkg",
                            lambda pkg: "grammar-blob", raising=False)
        rc = cli.main(["--debug", "list", "files"])
        assert rc == 0
        err = capsys.readouterr().err
        assert "--debug" in err
        assert "grammar-blob" in err
        assert "list files" in err


# ------------------------------------------------------- --idle-timeout (#42)

class TestIdleTimeoutFlag:
    """Per-invocation idle-unload deadline, following the --port/--threads
    value-flag pattern. The feature is the user-space watchdog; llama-server's
    own --sleep-idle-seconds (the CVE-2026-43631 trigger) never appears."""

    def _isolate(self, monkeypatch, tmp_path):
        monkeypatch.setenv("WHATISIT_CONFIG_DIR", str(tmp_path / "cfg"))
        monkeypatch.setenv("WHATISIT_DATA_DIR", str(tmp_path / "data"))

    def test_flag_parses(self):
        a = cli.QueryArgs(["--idle-timeout", "300", "list", "files"])
        assert a.idle_timeout == 300
        assert a.words == ["list", "files"]

    def test_defaults_to_none_when_absent(self):
        assert cli.QueryArgs(["list", "files"]).idle_timeout is None

    def test_missing_value_raises(self):
        with pytest.raises(ValueError, match="needs a value"):
            cli.QueryArgs(["--idle-timeout"])

    def test_negative_rejected_zero_accepted(self):
        with pytest.raises(ValueError, match="must be >= 0"):
            cli.QueryArgs(["--idle-timeout", "-1", "list", "files"])
        assert cli.QueryArgs(["--idle-timeout", "0",
                              "list", "files"]).idle_timeout == 0

    def test_stray_flag_is_reported_not_applied(self):
        # After the request text starts, the flag belongs to the question.
        a = cli.QueryArgs(["list", "files", "--idle-timeout", "300"])
        assert a.idle_timeout is None
        assert a.stray_flags == ["--idle-timeout"]

    def _capture_generate(self, monkeypatch, seen):
        monkeypatch.setattr(cli.engine, "generate",
                            lambda prompt, cfg, **k:
                                seen.update(cfg=dict(cfg))
                                or (["ls"], 0.01, "server"))

    def test_override_reaches_cmd_query(self, monkeypatch, tmp_path):
        self._isolate(monkeypatch, tmp_path)
        seen = {}
        self._capture_generate(monkeypatch, seen)
        assert cli.main(["--idle-timeout", "123", "list", "files"]) == 0
        assert seen["cfg"]["idle_timeout"] == 123

    def test_absent_leaves_default_and_zero_overrides_saved(
            self, monkeypatch, tmp_path):
        self._isolate(monkeypatch, tmp_path)
        seen = {}
        self._capture_generate(monkeypatch, seen)
        assert cli.main(["list", "files"]) == 0
        assert seen["cfg"]["idle_timeout"] == 0      # DEFAULTS: never unload
        cli.main(["config", "--set", "idle_timeout=300"])
        cap = {}
        monkeypatch.setattr(cli.engine, "generate",
                            lambda prompt, cfg, **k:
                                cap.update(cfg=dict(cfg))
                                or (["ls"], 0.01, "server"))
        assert cli.main(["list", "files"]) == 0
        assert cap["cfg"]["idle_timeout"] == 300     # persisted value wins
        assert cli.main(["--idle-timeout", "0", "list", "files"]) == 0
        assert cap["cfg"]["idle_timeout"] == 0       # explicit zero beats it
        # Per-invocation overrides must NOT reach config.json (cmd_query's
        # documented contract); the saved 300 has to survive untouched.
        from whatisit import config as cfg_mod
        assert cfg_mod.load_config()["idle_timeout"] == 300


class TestUpdateNotices:
    @pytest.fixture
    def shown(self, monkeypatch, tmp_path):
        monkeypatch.setenv("WHATISIT_CONFIG_DIR", str(tmp_path / "cfg"))
        monkeypatch.setenv("WHATISIT_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setattr(cli.engine, "generate", lambda *a, **k: (["ls"], 0.01, "server"))
        calls = []
        monkeypatch.setattr(cli.update, "notices", lambda cfg: calls.append(1) or ["newer"])
        return calls

    def _tty(self, monkeypatch, out, err):
        monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: out)
        monkeypatch.setattr(cli.sys.stderr, "isatty", lambda: err)

    def test_shown_after_the_answer_in_a_terminal(self, shown, monkeypatch, capsys):
        self._tty(monkeypatch, True, True)
        assert cli.main(["list", "files"]) == 0
        cap = capsys.readouterr()
        assert cap.out.strip() == "ls" and "newer" in cap.err

    @pytest.mark.parametrize("out,err", [(False, True), (True, False)])
    def test_not_shown_when_either_stream_is_redirected(self, shown, monkeypatch, out, err):
        self._tty(monkeypatch, out, err)
        assert cli.main(["list", "files"]) == 0
        assert shown == []

    def test_not_shown_with_quiet(self, shown, monkeypatch, capsys):
        self._tty(monkeypatch, True, True)
        assert cli.main(["-q", "list", "files"]) == 0
        assert shown == [] and capsys.readouterr().out == "ls\n"

    def test_a_failing_check_never_breaks_the_query(self, shown, monkeypatch):
        self._tty(monkeypatch, True, True)
        monkeypatch.setattr(cli.update, "notices", lambda cfg: 1 / 0)
        assert cli.main(["list", "files"]) == 0
