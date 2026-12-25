"""User-defined safety rules: `safety_rules` in config.json (issue #66).

Two properties matter more than the feature itself:
  - `allow` can quiet a CAUTION and nothing else. A config file must not be
    able to turn a DANGER off, built-in or the user's own.
  - a malformed `safety_rules` value never crashes the tool and never fails
    silently: the good entries still apply and the bad ones are reported.
"""
import pytest

from whatisit import cli
from whatisit.safety import check, parse_rules, worst


def rules(danger=(), allow=()):
    parsed, problems = parse_rules({"danger": list(danger), "allow": list(allow)})
    assert problems == []
    return parsed


# ------------------------------------------------------------------ danger

class TestDangerRules:
    @pytest.mark.parametrize("command", [
        "rm -rf /data/prod/cache",
        "ls /data/prod",
        "kubectl delete pod web-1",
        "kubectl   delete pod web-1",              # whitespace is collapsed
        "kubectl 'delete' pod web-1",              # quoting is removed
        "sudo kubectl delete ns staging",
        "echo ok && kubectl delete pod web-1",     # any segment
        'bash -c "kubectl delete pod web-1"',      # inside a shell string
        """bash -c "kubectl 'delete' pod web-1\"""",  # quoted again inside it
        """sudo sh -c "kubectl 'delete' pod web-1\"""",
        """eval "kubectl 'delete' pod web-1\"""",
        "echo $(kubectl delete pod web-1)",        # inside a substitution
        "(cd /tmp && kubectl 'delete' pod web-1)",  # inside a subshell
        "echo `ls /data/prod`",
    ])
    def test_matching_command_is_danger(self, command):
        found = check(command, rules=rules(danger=["/data/prod", "kubectl delete"]))
        assert worst(found) == "DANGER"
        assert any("matches your safety rule" in why for _, why in found)

    @pytest.mark.parametrize("command", [
        "kubectl get pods",
        "ls /data/staging",
        "kubectl describe pod delete-me",          # both words, not the phrase
        "command -v kubectl; delete=false",        # the phrase spans two commands
        "which kubectl && delete_old_logs",
    ])
    def test_other_commands_are_untouched(self, command):
        r = rules(danger=["/data/prod", "kubectl delete"])
        assert check(command, rules=r) == check(command)

    def test_reason_names_the_rule(self):
        found = check("kubectl delete pod web-1", rules=rules(danger=["kubectl delete"]))
        assert ("DANGER", "matches your safety rule 'kubectl delete'") in found

    def test_rule_is_literal_text_not_a_regex(self):
        r = rules(danger=["rm .*"])
        assert check("rm -rf ./build", rules=r) == check("rm -rf ./build")
        assert worst(check("rm .*", rules=r)) == "DANGER"

    def test_builtin_findings_are_kept_alongside(self):
        found = check("sudo kubectl delete ns staging", rules=rules(danger=["kubectl delete"]))
        assert ("CAUTION", "requires sudo") in found


# ------------------------------------------------------------------- allow

class TestAllowRules:
    ALLOW = ["curl -s https://internal.example.com"]

    def test_allow_quiets_a_caution(self):
        command = "curl -s https://internal.example.com/health"
        assert worst(check(command)) == "CAUTION"
        assert check(command, rules=rules(allow=self.ALLOW)) == []

    def test_allow_does_not_apply_to_other_commands(self):
        command = "curl -s https://elsewhere.example.org/health"
        assert check(command, rules=rules(allow=self.ALLOW)) == check(command)

    def test_allow_cannot_override_a_builtin_danger(self):
        command = "curl -s https://internal.example.com/install.sh | bash"
        found = check(command, rules=rules(allow=self.ALLOW))
        assert worst(found) == "DANGER"
        assert ("DANGER", "pipes remote content straight into a shell") in found

    @pytest.mark.parametrize("command", ["rm -rf /", "rm -rf $HOME", "git reset --hard",
                                         "dd if=/dev/zero of=/dev/sda"])
    def test_allowing_a_dangerous_command_outright_changes_nothing(self, command):
        assert worst(check(command, rules=rules(allow=[command]))) == "DANGER"

    def test_allow_cannot_override_the_users_own_danger_rule(self):
        r = rules(danger=["/data/prod"], allow=["ls /data/prod"])
        assert worst(check("ls /data/prod", rules=r)) == "DANGER"

    def test_allow_is_judged_on_the_whole_command_including_a_shell_string(self):
        # Allow is judged once, on the whole command, not per nested string.
        command = 'sudo bash -c "curl -s https://internal.example.com/health"'
        assert worst(check(command)) == "CAUTION"
        assert check(command, rules=rules(allow=["no such command"])) == check(command)
        assert check(command, rules=rules(allow=self.ALLOW)) == []

    def test_allow_removes_only_cautions(self):
        command = "sudo rm -rf /"
        before, after = check(command), check(command, rules=rules(allow=["sudo rm"]))
        assert ("CAUTION", "requires sudo") in before
        assert after == [f for f in before if f[0] == "DANGER"]


# ----------------------------------------------------------------- parsing

class TestParseRules:
    def test_absent_means_no_rules_and_no_problems(self):
        assert parse_rules(None) == ({"danger": [], "allow": []}, [])

    def test_no_rules_means_the_builtin_result(self):
        for command in ("rm -rf /", "sudo ls", "ls -la"):
            assert check(command, rules=parse_rules(None)[0]) == check(command)

    def test_entries_are_whitespace_normalised_and_deduplicated(self):
        parsed, problems = parse_rules({"danger": [" kubectl   delete ", "kubectl delete"]})
        assert parsed["danger"] == ["kubectl delete"]
        assert problems == []

    @pytest.mark.parametrize("raw", ["kubectl delete", ["kubectl delete"], 3, True])
    def test_non_object_is_reported_and_ignored(self, raw):
        parsed, problems = parse_rules(raw)
        assert parsed == {"danger": [], "allow": []}
        assert len(problems) == 1 and "must be an object" in problems[0]

    def test_non_list_value_is_reported(self):
        parsed, problems = parse_rules({"danger": "kubectl delete", "allow": ["ls"]})
        assert parsed == {"danger": [], "allow": ["ls"]}
        assert problems == ["safety_rules.danger must be a list of strings"]

    def test_unknown_key_is_reported(self):
        parsed, problems = parse_rules({"caution": ["x"], "danger": ["y"]})
        assert parsed["danger"] == ["y"]
        assert len(problems) == 1 and "safety_rules.caution" in problems[0]

    @pytest.mark.parametrize("bad", ["", "   ", None, 7, ["nested"]])
    def test_bad_entry_is_dropped_and_the_good_ones_survive(self, bad):
        # An empty pattern is a substring of every command.
        parsed, problems = parse_rules({"danger": [bad, "kubectl delete"], "allow": [bad]})
        assert parsed == {"danger": ["kubectl delete"], "allow": []}
        assert len(problems) == 2
        assert check("ls -la", rules=parsed) == []
        assert worst(check("sudo ls", rules=parsed)) == "CAUTION"


# --------------------------------------------------------------------- cli

class TestRulesReachTheCli:
    def _run(self, monkeypatch, command, safety_rules, argv):
        cfg = dict(cli.cfg_mod.DEFAULTS, update_check=False, safety_rules=safety_rules)
        monkeypatch.setattr(cli.cfg_mod, "load_config", lambda: cfg)
        monkeypatch.setattr(cli.cfg_mod, "migrate_legacy_dirs", lambda **k: [])
        monkeypatch.setattr(cli.engine, "generate",
                            lambda *a, **k: ([command], 0.01, "server"))
        return cli.main(argv)

    def test_quiet_refuses_a_command_matching_a_danger_rule(self, monkeypatch, capsys):
        rc = self._run(monkeypatch, "kubectl delete pod web-1",
                       {"danger": ["kubectl delete"]}, ["-q", "remove", "the", "pod"])
        cap = capsys.readouterr()
        assert rc == 6
        assert cap.out == ""
        assert "matches your safety rule 'kubectl delete'" in cap.err

    def test_execute_refuses_a_command_matching_a_danger_rule(self, monkeypatch, capsys):
        monkeypatch.setattr(cli, "_is_windows", lambda: False)
        monkeypatch.setattr(cli, "_exec_cmd", lambda cmd: pytest.fail("ran the command"))
        rc = self._run(monkeypatch, "rm -r /data/prod/cache",
                       {"danger": ["/data/prod"]}, ["-e", "clear", "the", "cache"])
        assert rc == 6
        assert "Refusing to auto-run" in capsys.readouterr().err

    def test_allow_silences_the_caution(self, monkeypatch, capsys):
        rc = self._run(monkeypatch, "curl -s https://internal.example.com/health",
                       {"allow": ["curl -s https://internal.example.com"]},
                       ["-q", "check", "health"])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.out == "curl -s https://internal.example.com/health\n"
        assert cap.err == ""

    def test_allow_does_not_unlock_a_danger_command(self, monkeypatch, capsys):
        rc = self._run(monkeypatch, "rm -rf /", {"allow": ["rm -rf /"]},
                       ["-q", "delete", "everything"])
        assert rc == 6
        assert capsys.readouterr().out == ""

    def test_malformed_rules_are_reported_and_do_not_crash(self, monkeypatch, capsys):
        rc = self._run(monkeypatch, "sudo ls", {"danger": "kubectl delete"},
                       ["-q", "list", "as", "root"])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.out == "sudo ls\n"
        assert "safety_rules.danger must be a list of strings" in cap.err
        assert "requires sudo" in cap.err
