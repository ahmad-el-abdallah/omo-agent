"""install.sh: the parts that can be checked without installing anything (the real runs are in docs/DEVELOPMENT.md#testing-the-installer: an isolated fake HOME on Arch,
and containers for Ubuntu / Debian).

    python3 -m unittest discover -s ui/tests
"""
import os
import re
import shutil
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
INSTALL = os.path.join(ROOT, "install.sh")


def run(args, path=None, env=None):
    e = dict(os.environ, **(env or {}))
    if path is not None:
        e["PATH"] = path
    p = subprocess.run(["bash", INSTALL, *args], env=e, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout + p.stderr


class InstallerTests(unittest.TestCase):
    def test_syntax(self):
        self.assertEqual(subprocess.run(["bash", "-n", INSTALL]).returncode, 0)

    def test_help_lists_the_modes(self):
        rc, out = run(["--help"])
        self.assertEqual(rc, 0)
        for word in ("--mode app|web|both", "--service", "--model", "--cpu"):
            self.assertIn(word, out)

    def test_a_bad_mode_or_model_is_refused_before_anything_happens(self):
        rc, out = run(["--mode", "window"])
        self.assertEqual(rc, 2)
        self.assertIn("--mode must be app, web or both", out)
        self.assertEqual(run(["--mode"])[0], 2)
        self.assertEqual(run(["--model", "huge"])[0], 2)
        self.assertEqual(run(["--wat"])[0], 2)

    def sandbox(self, fakes=()):
        """a PATH with only the basic tools (and the fake programs given) and a throw-away HOME: the installer can run up to its first real action"""
        tmp = tempfile.mkdtemp(prefix="inst-path-")
        self.addCleanup(shutil.rmtree, tmp, True)
        bin_dir, home = os.path.join(tmp, "bin"), os.path.join(tmp, "home")
        os.makedirs(bin_dir)
        os.makedirs(home)
        for tool in ("bash", "dirname", "id", "cat", "tee", "mkdir", "date", "env", "sed", "tr", "uname", "python3", "nproc", "grep", "awk", "touch"):
            src = shutil.which(tool)
            if src:
                os.symlink(src, os.path.join(bin_dir, tool))
        for name, body in fakes:
            with open(os.path.join(bin_dir, name), "w") as f:
                f.write("#!/bin/sh\n" + body + "\n")
            os.chmod(os.path.join(bin_dir, name), 0o755)
        return bin_dir, home

    def test_a_system_with_neither_pacman_nor_apt_gets_a_clear_message_and_a_failed_status(self):
        bin_dir, home = self.sandbox()
        rc, out = run(["--yes", "--model", "none", "--mode", "web"], path=bin_dir, env={"HOME": home})
        self.assertEqual(rc, 1, out)
        self.assertIn("Arch / Omarchy (pacman) and Debian / Ubuntu (apt)", out)
        self.assertIn("start-here.sh", out)                                         # and where to go instead
        self.assertEqual(open(os.path.join(home, ".local/share/omega-agent/setup.status")).read().strip(), "failed")

    def mode_line(self, args=(), env=None, installed_window=False):
        bin_dir, home = self.sandbox([("pacman", "exit 0"), ("make", "exit 1"), ("lspci", "exit 0")])
        if installed_window:
            os.makedirs(os.path.join(home, ".local/share/omega-agent"))
            open(os.path.join(home, ".local/share/omega-agent/omega_agent.py"), "w").write("")
        e = {"HOME": home, "WAYLAND_DISPLAY": "", "DISPLAY": ""}
        e.update(env or {})
        rc, out = run(["--yes", "--model", "none", "--cpu", *args], path=bin_dir, env=e)
        return re.search(r"system: (\w+), mode: (\w+)", out), out

    def test_no_mode_means_the_window_on_a_desktop_or_where_it_is_installed_and_the_web_service_otherwise(self):
        m, out = self.mode_line()
        self.assertEqual(m.groups(), ("pacman", "web"), out)                        # no display, no window installed
        self.assertEqual(self.mode_line(env={"WAYLAND_DISPLAY": "wayland-1"})[0].group(2), "app")
        self.assertEqual(self.mode_line(env={"DISPLAY": ":0"})[0].group(2), "app")
        self.assertEqual(self.mode_line(installed_window=True)[0].group(2), "app")  # an upgrade never flips, whatever the environment
        for mode in ("web", "app", "both"):
            self.assertEqual(self.mode_line(("--mode", mode), env={"WAYLAND_DISPLAY": "wayland-1"})[0].group(2), mode)

    def test_the_packages_per_system_and_mode_are_what_the_docs_say(self):
        src = open(INSTALL).read()
        arch = re.search(r"pacman\) pkgs=\((.*?)\)\n\s+case \$mode in app\|both\) pkgs\+=\((.*?)\)", src, re.S)
        apt = re.search(r"apt\)\s+pkgs=\((.*?)\)\n\s+case \$mode in app\|both\) pkgs\+=\((.*?)\)", src, re.S)
        self.assertIn("pciutils", arch.group(1))
        self.assertNotIn("gtk3", arch.group(1))                                     # web mode installs no GUI packages
        self.assertIn("gtk3", arch.group(2))
        self.assertIn("ca-certificates", apt.group(1))                              # a minimal image cannot clone or download without it
        self.assertIn("build-essential", apt.group(1))
        self.assertNotIn("gir1.2-gtk-3.0", apt.group(1))
        self.assertIn("gir1.2-webkit2-4.1", apt.group(2))

    def test_root_without_sudo_and_no_sudo_at_all_are_handled(self):
        src = open(INSTALL).read()
        self.assertIn('if [ "$(id -u)" = 0 ]; then SUDO=""', src)
        self.assertIn("needs root or sudo", src)

    def test_nothing_hardcodes_the_arch_cuda_path_or_python(self):
        src = open(INSTALL).read()
        self.assertNotIn("CUDA_HOME=/opt/cuda", src.replace('# CUDA_HOME other', ''))
        self.assertNotIn("/usr/bin/python3", src)


if __name__ == "__main__":
    unittest.main()


class TorStepTests(unittest.TestCase):
    """the optional Tor step: who gets it, and that --yes (the scripted path) does not"""

    @staticmethod
    def decide(want_tor="ask", yes="0", tty_text=None, answer=""):
        with tempfile.TemporaryDirectory() as d:
            tty = os.path.join(d, "tty")
            if tty_text is not None:
                with open(tty, "w") as f:
                    f.write(tty_text)
            script = "source <(sed -n '/^decide_tor() {/,/^}/p' %s); want_tor=%s; yes=%s; decide_tor %s" % (INSTALL, want_tor, yes, answer)
            p = subprocess.run(["bash", "-c", script], env=dict(os.environ, OMEGA_SETUP_TTY=tty), capture_output=True, text=True, timeout=20,
                               stdin=subprocess.DEVNULL)
            return p.stdout.strip()

    def test_the_flags_decide_by_themselves(self):
        self.assertEqual(self.decide("yes", "1"), "yes")                 # --tor installs, even with --yes
        self.assertEqual(self.decide("no", "0", tty_text="y\n"), "no")   # --no-tor skips, even when asked to say yes

    def test_yes_alone_does_not_install_a_system_daemon(self):
        self.assertEqual(self.decide("ask", "1", tty_text="y\n"), "no")

    def test_a_run_with_no_terminal_does_not_install_it(self):
        self.assertEqual(self.decide("ask", "0"), "no")

    def test_on_a_terminal_it_asks_and_the_default_is_yes(self):
        self.assertEqual(self.decide("ask", "0", tty_text="\n"), "yes")
        self.assertEqual(self.decide("ask", "0", tty_text="y\n"), "yes")
        self.assertEqual(self.decide("ask", "0", tty_text="n\n"), "no")
        self.assertEqual(self.decide("ask", "0", tty_text="No\n"), "no")

    def test_the_flags_are_documented_and_accepted(self):
        rc, out = run(["--help"])
        self.assertEqual(rc, 0)
        for word in ("--tor", "--no-tor"):
            self.assertIn(word, out)
        self.assertEqual(run(["--bogus"])[0], 2)

    def test_the_optional_step_cannot_end_the_install_without_sudo(self):
        text = open(INSTALL).read()
        step = text[text.index("install_tor() {"):text.index('if [ "$(decide_tor)" = yes ]')]
        self.assertLess(step.index('"$SUDO" = "__none__"'), step.index("pm_install tor"))     # checked before pm_install can die
