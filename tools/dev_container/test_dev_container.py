# Copyright (c) 2026, Nicholas Palomo. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Pins what the ROS-free dev container, its image and CI's copy of its setup provide.

The processes talk over Eclipse Zenoh + Protocol Buffers and draw with Rerun (legged_nmpc/docs/distributed_runtime), so the
image is plain Ubuntu with Pinocchio from robotpkg and one VNC display for the MuJoCo viewer and the operator GUI. These
tests keep ROS from coming back through the image, CI or the container definition; keep the image, CI and the local CI
emulator on one base, one Pinocchio and one environment; and keep the ports the processes listen on published. They
assert properties (the copies agree, every node of the network file is published) rather than versions, so that moving
to a new release is an edit in one place and not a test failure.
"""

import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import tempfile
import types
import unittest
from unittest import mock

from tools.python import repository_files


def _without_comment_lines(text: str) -> str:
    """The text without its full-line `#` comments, which may name what a file deliberately does NOT do."""
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )


def _installed_packages(text: str) -> list[str]:
    """The arguments of every `apt-get install` in a script, Dockerfile or workflow, without options or versions."""
    joined = _without_comment_lines(text).replace("\\\n", " ")
    packages = []
    for match in re.finditer(r"apt-get install([^\n]*)", joined):
        for word in match.group(1).split():
            if word in ("&&", "||", ";", "|"):
                break
            if not word.startswith("-") and not word.startswith("$"):
                packages.append(word.split("=")[0])
    return packages


def _dependency_list() -> list[str]:
    return [
        line.strip()
        for line in _without_comment_lines(
            repository_files.read_repository_file("dependencies.txt")
        ).splitlines()
        if line.strip()
    ]


# The files that define the dev container, its image and CI's copy of the image's setup.
_CONTAINER_FILES = (
    "dependencies.txt",
    "docker/Dockerfile",
    "docker/install_robotpkg.sh",
    "docker-compose.yaml",
    "docker-compose.bridge.yaml",
    "docker-compose.gpu.yaml",
    "setup_env.sh",
    ".devcontainer/devcontainer.json",
    ".devcontainer/post_create.sh",
    ".devcontainer/shell_init.sh",
    ".devcontainer/start_vnc.sh",
    ".devcontainer/openbox_layout.py",
    ".github/workflows/build_test.yml",
    "tools/ci_local.sh",
)

# What a ROS install leaves in such a file: its images and packages, its prefix, its environment and its tools.
_ROS_TRACES = re.compile(
    r"\bros:\w"
    r"|\bros-\$\{"
    r"|\bros-(?:jazzy|humble|iron|rolling)-"
    r"|/opt/ros\b"
    r"|\bROS_DISTRO\b"
    r"|\bROS_DOMAIN_ID\b"
    r"|\bRMW_IMPLEMENTATION\b"
    r"|\bros2 (?:launch|run)\b"
)

# The second VNC display that only PlotJuggler used, and the PUB ports of the ZeroMQ bus of an earlier design.
_REMOVED_PORTS = {5903, 6082, 5600, 5610, 5620}
_PLOTJUGGLER_DISPLAY_TRACES = re.compile(
    r"PLOTJUGGLER_DISPLAY|\bPJ_[A-Z_]+|Xvfb[^\n]*:100\b|DISPLAY=:100\b"
)


# What a contributor is asked for: the issue templates.
_ISSUE_TEMPLATES = (
    ".github/ISSUE_TEMPLATE/bug_report.md",
    ".github/ISSUE_TEMPLATE/feature_request.md",
)


class NoRosTest(unittest.TestCase):
    def test_no_issue_template_asks_for_ros(self):
        for path in _ISSUE_TEMPLATES:
            with self.subTest(path=path):
                self.assertNotRegex(
                    repository_files.read_repository_file(path),
                    r"\bROS\b|\bJazzy\b|\bHumble\b|\bcolcon\b",
                )

    def test_no_file_installs_or_configures_ros(self):
        for path in _CONTAINER_FILES:
            with self.subTest(path=path):
                found = _ROS_TRACES.findall(
                    repository_files.read_repository_file(path)
                )
                self.assertEqual(found, [], f"{path} still refers to ROS")

    def test_nothing_starts_or_names_the_plotjuggler_display(self):
        for path in _CONTAINER_FILES:
            with self.subTest(path=path):
                self.assertIsNone(
                    _PLOTJUGGLER_DISPLAY_TRACES.search(
                        repository_files.read_repository_file(path)
                    )
                )


class BaseImageTest(unittest.TestCase):
    def test_the_image_ci_and_the_emulator_share_one_ubuntu_base(self):
        dockerfile = repository_files.read_repository_file("docker/Dockerfile")
        image = re.search(r"^ARG BASE_IMAGE=(\S+)$", dockerfile, re.MULTILINE)
        workflow = re.search(
            r"^    container: (\S+)$",
            repository_files.read_repository_file(
                ".github/workflows/build_test.yml"
            ),
            re.M,
        )
        emulator = re.search(
            r'^CI_IMAGE="(\S+)"$',
            repository_files.read_repository_file("tools/ci_local.sh"),
            re.M,
        )
        assert (
            image is not None and workflow is not None and emulator is not None
        )
        self.assertRegex(image.group(1), r"^ubuntu:\d+\.\d+$")
        self.assertEqual(workflow.group(1), image.group(1))
        self.assertEqual(emulator.group(1), image.group(1))
        self.assertRegex(dockerfile, r"(?m)^FROM \$\{BASE_IMAGE\} AS base$")


class NoninteractiveAptTest(unittest.TestCase):
    """A plain Ubuntu image asks tzdata's debconf question, which python3-pip pulls in, and waits for an answer."""

    def test_the_image_ci_and_the_emulator_install_without_a_prompt(self):
        self.assertRegex(
            repository_files.read_repository_file("docker/Dockerfile"),
            r"(?m)^ENV DEBIAN_FRONTEND=noninteractive",
        )
        self.assertRegex(
            repository_files.read_repository_file(
                ".github/workflows/build_test.yml"
            ),
            r"(?m)^    env:\n(?:      \w+: \S+\n)*      DEBIAN_FRONTEND:"
            r" noninteractive$",
        )
        self.assertRegex(
            repository_files.read_repository_file("tools/ci_local.sh"),
            r"(?m)^CI_ENVIRONMENT=\(.*-e DEBIAN_FRONTEND=noninteractive.*\)$",
        )
        self.assertRegex(
            repository_files.read_repository_file("tools/ci_local.sh"),
            r'docker run --rm [^\n]*"\$\{CI_ENVIRONMENT\[@\]\}"',
        )


class PinocchioTest(unittest.TestCase):
    def setUp(self):
        self.script = repository_files.read_repository_file(
            "docker/install_robotpkg.sh"
        )
        self.dockerfile = repository_files.read_repository_file(
            "docker/Dockerfile"
        )
        self.workflow = repository_files.read_repository_file(
            ".github/workflows/build_test.yml"
        )
        self.emulator = repository_files.read_repository_file(
            "tools/ci_local.sh"
        )

    def _run_with_a_key_of_fingerprint(
        self, fingerprint: str
    ) -> subprocess.CompletedProcess:
        """Runs install_robotpkg.sh on amd64 with stand-ins whose key has `fingerprint`; stdout lists what it ran."""
        with tempfile.TemporaryDirectory() as directory:
            stand_ins = {
                "dpkg": "echo amd64",
                "apt-get": 'echo "apt-get $*"',
                "install": 'echo "install $*"',
                "curl": 'for last; do :; done; : > "${last}"',
                "gpg": f"echo 'fpr:::::::::{fingerprint}:'",
            }
            for name, body in stand_ins.items():
                path = os.path.join(directory, name)
                with open(path, "w", encoding="utf-8") as stream:
                    stream.write(f"#!/bin/sh\n{body}\n")
                os.chmod(path, 0o755)
            return subprocess.run(
                [
                    "sh",
                    repository_files.repository_file(
                        "docker/install_robotpkg.sh"
                    ),
                ],
                capture_output=True,
                text=True,
                env={**os.environ, "PATH": f"{directory}:{os.environ['PATH']}"},
                check=False,  # The tests check the return code.
            )

    def test_one_script_installs_it_for_the_image_ci_and_the_emulator(self):
        for text in (self.dockerfile, self.workflow, self.emulator):
            self.assertRegex(
                _without_comment_lines(text), r"\bsh \S*install_robotpkg\.sh"
            )
        # And nothing installs a second Pinocchio beside it.
        for path in (
            "docker/Dockerfile",
            ".github/workflows/build_test.yml",
            "tools/ci_local.sh",
        ):
            with self.subTest(path=path):
                self.assertEqual(
                    [
                        p
                        for p in _installed_packages(
                            repository_files.read_repository_file(path)
                        )
                        if "pinocchio" in p or p.startswith("robotpkg")
                    ],
                    [],
                )
        self.assertEqual(
            [p for p in _dependency_list() if "pinocchio" in p], []
        )

    def test_the_library_and_its_bindings_are_pinned_to_one_release(self):
        version = re.search(
            r'^PINOCCHIO_VERSION="(\d+\.\d+\.\d+)"$', self.script, re.M
        )
        self.assertIsNotNone(
            version, "PINOCCHIO_VERSION is not a full x.y.z release"
        )
        packages = re.search(
            r'^PINOCCHIO_PACKAGES="([^"]+)"$', self.script, re.M
        )
        assert packages is not None
        self.assertEqual(
            sorted(
                re.sub(r"py\d+", "pyXY", p) for p in packages.group(1).split()
            ),
            [
                "robotpkg-pinocchio=${PINOCCHIO_VERSION}",
                "robotpkg-pyXY-pinocchio=${PINOCCHIO_VERSION}",
            ],
        )

    def test_the_key_is_checked_and_trusted_for_the_robotpkg_source_only(self):
        fingerprint = re.search(
            r'^ROBOTPKG_KEY_FINGERPRINT="([0-9A-F]+)"$', self.script, re.M
        )
        assert fingerprint is not None
        self.assertEqual(
            len(fingerprint.group(1)), 40, "not a full OpenPGP v4 fingerprint"
        )
        # A key of another fingerprint is refused before apt trusts it or installs anything.
        refused = self._run_with_a_key_of_fingerprint("0" * 40)
        self.assertEqual(refused.returncode, 1)
        self.assertIn(fingerprint.group(1), refused.stderr)
        self.assertNotIn("install -m", refused.stdout)
        self.assertNotIn("robotpkg-pinocchio", refused.stdout)
        # The right key is installed into the keyring.
        accepted = self._run_with_a_key_of_fingerprint(fingerprint.group(1))
        self.assertRegex(
            accepted.stdout, r"install -m 0644 \S+ /etc/apt/keyrings/"
        )
        self.assertRegex(
            self.script, r'(?m)^KEYRING="/etc/apt/keyrings/[\w.-]+\.asc"$'
        )
        self.assertIn("signed-by=${KEYRING}", self.script)
        # apt-key would trust the key for every source on the system.
        for text in (self.script, self.dockerfile):
            self.assertNotIn("apt-key", _without_comment_lines(text))

    def test_the_script_is_posix_sh_and_keeps_the_apt_lists_ci_needs(self):
        self.assertTrue(self.script.startswith("#!/bin/sh\n"))
        self.assertNotIn("[[", self.script)
        # CI installs dependencies.txt right after the script without another `apt-get update`.
        self.assertNotIn(
            "/var/lib/apt/lists", _without_comment_lines(self.script)
        )
        subprocess.run(
            [
                "sh",
                "-n",
                repository_files.repository_file("docker/install_robotpkg.sh"),
            ],
            check=True,
        )

    def test_the_python_path_is_the_python_the_bindings_are_built_for(self):
        python = re.search(r"robotpkg-py(\d)(\d+)-pinocchio", self.script)
        assert python is not None
        site_packages = (
            "/opt/openrobots/lib/python%s.%s/site-packages" % python.groups()
        )
        self.assertIn('PYTHONPATH="%s' % site_packages, self.dockerfile)
        self.assertIn('echo "PYTHONPATH=%s"' % site_packages, self.workflow)
        self.assertIn("export PYTHONPATH=%s" % site_packages, self.emulator)


def _dockerfile_robotpkg_environment() -> dict[str, str]:
    """NAME -> the directory the image's robotpkg ENV puts first on it."""
    block = re.search(
        r"# LINT\.IfChange\(robotpkg_environment\)\n(.*?)# LINT\.ThenChange",
        repository_files.read_repository_file("docker/Dockerfile"),
        re.S,
    )
    assert (
        block is not None
    ), "docker/Dockerfile has no robotpkg_environment block"
    return dict(re.findall(r'(\w+)="([^":$]+)', block.group(1)))


class EnvironmentTest(unittest.TestCase):
    def test_the_image_ci_and_the_emulator_set_one_environment(self):
        image = _dockerfile_robotpkg_environment()
        self.assertEqual(
            sorted(image),
            ["CMAKE_PREFIX_PATH", "PATH", "PKG_CONFIG_PATH", "PYTHONPATH"],
        )
        workflow = repository_files.read_repository_file(
            ".github/workflows/build_test.yml"
        )
        ci = dict(re.findall(r'echo "(\w+)=(\S+)" >> "\$GITHUB_ENV"', workflow))
        path = re.search(r'echo "(\S+)" >> "\$GITHUB_PATH"', workflow)
        assert path is not None, "the workflow puts nothing on GITHUB_PATH"
        ci["PATH"] = path.group(1)
        self.assertEqual(ci, image)
        emulator = dict(
            re.findall(
                r"^\s*export (\w+)=([^:\s]+)",
                repository_files.read_repository_file("tools/ci_local.sh"),
                re.M,
            )
        )
        self.assertEqual(emulator, image)

    def test_robotpkg_stays_off_the_library_path(self):
        # Nothing needs it, and robotpkg ships a libblasfeo.so of another version than the solver's: on
        # LD_LIBRARY_PATH it would outrank the RUNPATH of every binary started from that shell.
        for path in (
            "docker/Dockerfile",
            ".github/workflows/build_test.yml",
            "tools/ci_local.sh",
            "setup_env.sh",
        ):
            with self.subTest(path=path):
                self.assertNotRegex(
                    _without_comment_lines(
                        repository_files.read_repository_file(path)
                    ),
                    r"LD_LIBRARY_PATH\W+/opt/openrobots",
                )


class SystemPackagesTest(unittest.TestCase):
    def test_no_boost_package_is_installed_explicitly(self):
        # Boost reaches the system only as a dependency of Pinocchio and coal (docker/install_robotpkg.sh).
        installed = _dependency_list()
        for path in (
            "docker/Dockerfile",
            "docker/install_robotpkg.sh",
            ".github/workflows/build_test.yml",
        ):
            installed += _installed_packages(
                repository_files.read_repository_file(path)
            )
        self.assertIn(
            "libeigen3-dev", installed, "the package lists were not read"
        )
        self.assertEqual([p for p in installed if "boost" in p], [])

    def test_the_image_installs_every_program_start_vnc_calls(self):
        start_vnc = repository_files.read_repository_file(
            ".devcontainer/start_vnc.sh"
        )
        installed = set(
            _installed_packages(
                repository_files.read_repository_file("docker/Dockerfile")
            )
            + _dependency_list()
        )
        for program, package in (
            ("Xvfb", "xvfb"),
            ("x11vnc", "x11vnc"),
            ("websockify", "websockify"),
            ("openbox", "openbox"),
            ("xsetroot", "x11-xserver-utils"),
            ("fuser", "psmisc"),
            ("ip", "iproute2"),
        ):
            with self.subTest(program=program):
                self.assertRegex(start_vnc, r"\b%s\b" % program)
                self.assertIn(package, installed)
        self.assertIn("novnc", installed)

    def test_the_image_installs_the_dependency_list_as_ci_does(self):
        def installs(path: str) -> list[str]:
            # The command with the list's directory left out: the image copies the list to /tmp.
            return [
                f"{match.group(1)}{match.group(2)}"
                for match in re.finditer(
                    r"(grep -v \S+ )\S*?(dependencies\.txt \| xargs apt-get"
                    r" install[ \w-]*?)\s*(?:&&|$)",
                    _without_comment_lines(
                        repository_files.read_repository_file(path)
                    ),
                    re.M,
                )
            ]

        workflow = installs(".github/workflows/build_test.yml")
        self.assertTrue(workflow)
        dockerfile = installs("docker/Dockerfile")
        self.assertTrue(dockerfile)
        self.assertEqual(set(dockerfile), set(workflow))


# A `ports:` entry of compose's short syntax: "[<host address>:]<host port>[-<last>]:<container port>[-<last>][/tcp|udp]",
# the address an IPv4 one or a bracketed IPv6 one.
_PORT_ENTRY_RE = re.compile(
    r'^\s+- "(?:(\d{1,3}(?:\.\d{1,3}){3}|\[[0-9A-Fa-f:]+\]):)?'
    r'(\d+)(?:-(\d+))?:(\d+)(?:-(\d+))?(?:/(?:tcp|udp))?"$',
    re.M,
)


def _published_addresses(compose: str) -> dict[int, str]:
    """Container port -> the host address of its `ports:` entry ("" for every interface), ranges expanded."""
    addresses: dict[int, str] = {}
    for address, _, _, first, last in _PORT_ENTRY_RE.findall(compose):
        for port in range(int(first), int(last or first) + 1):
            addresses[port] = address
    return addresses


def _published_ports(compose: str) -> dict[int, int]:
    """Container port -> host port of every `ports:` entry of a compose file, ranges expanded.

    Args:
        compose: The compose file's text. An entry may specify the host address it is published on
            ("127.0.0.1:6090:6090/tcp"), which _published_addresses returns.

    Returns:
        The host port of each published container port; an entry this parser does not recognize is left out.
    """
    published: dict[int, int] = {}
    for _, host_first, host_last, first, last in _PORT_ENTRY_RE.findall(
        compose
    ):
        host_ports = range(int(host_first), int(host_last or host_first) + 1)
        container_ports = range(int(first), int(last or first) + 1)
        published.update(zip(container_ports, host_ports))
    return published


def _devcontainer() -> dict:
    """devcontainer.json, which is JSON with full-line // comments."""
    text = repository_files.read_repository_file(
        ".devcontainer/devcontainer.json"
    )
    return json.loads(
        "\n".join(
            line
            for line in text.splitlines()
            if not line.lstrip().startswith("//")
        )
    )


class HostNetworkTest(unittest.TestCase):
    """On Linux the dev container runs on the host's network, so the bus reaches other containers and machines.

    They are reached at the network file's addresses; docker-compose.bridge.yaml is the Docker Desktop override that
    publishes the ports.
    """

    def test_the_dev_container_uses_the_host_network_and_publishes_nothing(
        self,
    ):
        compose = _without_comment_lines(
            repository_files.read_repository_file("docker-compose.yaml")
        )
        self.assertRegex(compose, r"(?m)^\s+network_mode: host$")
        # Docker discards published ports on the host network and refuses a `dns` option there.
        self.assertNotRegex(compose, r"(?m)^\s+ports:")
        self.assertNotRegex(compose, r"(?m)^\s+dns:")
        self.assertEqual(_published_ports(compose), {})

    def test_the_bridge_override_gives_the_container_a_network_of_its_own(self):
        override = _without_comment_lines(
            repository_files.read_repository_file("docker-compose.bridge.yaml")
        )
        self.assertRegex(override, r"(?m)^\s+network_mode: bridge$")
        self.assertRegex(override, r"(?m)^\s+dns:")


# LINT.IfChange(dev_container_bazel_cache)
class BazelCacheTest(unittest.TestCase):
    """The dev container's Bazel caches live on the host, below the mounted checkout's grandparent."""

    def test_compose_mounts_the_cache_rc_as_bazels_system_rc(self):
        compose = _without_comment_lines(
            repository_files.read_repository_file("docker-compose.yaml")
        )
        self.assertRegex(
            compose,
            r"(?m)^      - \./\.devcontainer/bazel\.bazelrc:/etc/bazel\.bazelrc:"
            r"cached,ro$",
        )

    def test_the_caches_are_on_the_mount_and_bounded(self):
        rc = _without_comment_lines(
            repository_files.read_repository_file(".devcontainer/bazel.bazelrc")
        )
        mount = re.search(
            r"(?m)^      - \.\./\.\.:(\S+):delegated$",
            repository_files.read_repository_file("docker-compose.yaml"),
        )
        assert mount is not None
        for flag in ("disk_cache", "repository_cache"):
            match = re.search(rf"(?m)^build --{flag}=(\S+)$", rc)
            assert match is not None, flag
            self.assertTrue(
                match.group(1).startswith(f"{mount.group(1)}/.cache/"),
                f"--{flag} must be on the host, below the mount",
            )
        self.assertRegex(
            rc, r"(?m)^build --experimental_disk_cache_gc_max_size=\d+G$"
        )

    def test_the_container_resets_a_stale_cache_before_any_build(self):
        compose = repository_files.read_repository_file("docker-compose.yaml")
        rc = repository_files.read_repository_file(
            ".devcontainer/bazel.bazelrc"
        )
        disk_cache = re.search(r"(?m)^build --disk_cache=(\S+)/bazel-disk$", rc)
        assert disk_cache is not None
        reset = compose.index(
            "sh .devcontainer/reset_stale_bazel_cache.sh"
            f" {disk_cache.group(1)};"
        )
        self.assertLess(reset, compose.index("tools.ide.compile_commands"))


class ResetStaleBazelCacheTest(unittest.TestCase):
    """reset_stale_bazel_cache.sh keeps the disk cache of the same image's packages and deletes any other's."""

    def setUp(self):
        # pylint: disable-next=consider-using-with  # tearDown() deletes it.
        self.directory = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.directory.name, "cache")
        self.bin = os.path.join(self.directory.name, "bin")
        os.makedirs(self.bin)
        self.packages = "gcc 13.3.0 amd64\nlibc6 2.39 amd64\n"
        self.write_stand_in("uname", "echo x86_64")
        self.write_stand_in(
            "dpkg-query", f"cat {os.path.join(self.directory.name, 'dpkg')}"
        )

    def tearDown(self):
        self.directory.cleanup()

    def write_stand_in(self, name: str, body: str) -> None:
        """Writes an executable stand-in for a command the script runs."""
        path = os.path.join(self.bin, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"#!/bin/sh\n{body}\n")
        os.chmod(path, 0o755)

    def run_script(self) -> subprocess.CompletedProcess:
        """Runs the script on the cache root with the stand-ins' packages."""
        with open(
            os.path.join(self.directory.name, "dpkg"), "w", encoding="utf-8"
        ) as f:
            f.write(self.packages)
        environment = dict(os.environ)
        environment["PATH"] = f"{self.bin}{os.pathsep}{environment['PATH']}"
        return subprocess.run(
            [
                "sh",
                repository_files.repository_file(
                    ".devcontainer/reset_stale_bazel_cache.sh"
                ),
                self.root,
            ],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    def fill_disk_cache(self) -> str:
        """Puts an output in the disk cache and returns its path."""
        output = os.path.join(self.root, "bazel-disk", "cas", "entry")
        os.makedirs(os.path.dirname(output), exist_ok=True)
        with open(output, "w", encoding="utf-8") as f:
            f.write("object")
        return output

    def test_the_same_packages_keep_the_cache(self):
        self.assertEqual(self.run_script().returncode, 0)
        output = self.fill_disk_cache()
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(os.path.exists(output))

    def test_a_changed_package_deletes_the_disk_cache_only(self):
        self.assertEqual(self.run_script().returncode, 0)
        output = self.fill_disk_cache()
        downloads = os.path.join(self.root, "bazel-repository")
        os.makedirs(downloads)
        self.packages = "gcc 13.3.1 amd64\nlibc6 2.39 amd64\n"
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(os.path.exists(output))
        self.assertTrue(os.path.isdir(downloads))
        self.assertIn("deleting", result.stderr)
        # The cache now belongs to the new packages.
        output = self.fill_disk_cache()
        self.assertEqual(self.run_script().returncode, 0)
        self.assertTrue(os.path.exists(output))

    def test_a_cache_without_a_fingerprint_is_deleted(self):
        output = self.fill_disk_cache()
        self.assertEqual(self.run_script().returncode, 0)
        self.assertFalse(os.path.exists(output))

    def test_the_package_order_does_not_matter(self):
        self.assertEqual(self.run_script().returncode, 0)
        output = self.fill_disk_cache()
        self.packages = "libc6 2.39 amd64\ngcc 13.3.0 amd64\n"
        self.assertEqual(self.run_script().returncode, 0)
        self.assertTrue(os.path.exists(output))

    def test_an_empty_root_is_refused(self):
        result = subprocess.run(
            [
                "sh",
                repository_files.repository_file(
                    ".devcontainer/reset_stale_bazel_cache.sh"
                ),
                "",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)


# LINT.ThenChange(//.devcontainer/bazel.bazelrc:dev_container_bazel_cache, //docker-compose.yaml:dev_container_bazel_rc)
class RealtimePriorityTest(unittest.TestCase):
    """The container's non-root user may give the MPC's solver threads a realtime priority."""

    def test_the_dev_container_allows_every_realtime_priority(self):
        compose = _without_comment_lines(
            repository_files.read_repository_file("docker-compose.yaml")
        )
        self.assertRegex(compose, r"(?m)^    ulimits:\n      rtprio: 99$")


class PublishedPortsParserTest(unittest.TestCase):
    """The parser of compose's `ports:` entries, on entries with and without a host address."""

    _COMPOSE = (
        "    ports:\n"
        '      - "5600-5602:5600-5602/tcp"\n'
        '      - "127.0.0.1:6090:6090/tcp"\n'
        '      - "[::1]:7000:7001"\n'
        '      - "8888:8888"\n'
    )

    def test_an_entry_with_a_host_address_is_published_at_its_ports(self):
        self.assertEqual(
            _published_ports(self._COMPOSE),
            {
                5600: 5600,
                5601: 5601,
                5602: 5602,
                6090: 6090,
                7001: 7000,
                8888: 8888,
            },
        )

    def test_the_host_address_of_each_entry(self):
        self.assertEqual(
            _published_addresses(self._COMPOSE),
            {
                5600: "",
                5601: "",
                5602: "",
                6090: "127.0.0.1",
                7001: "[::1]",
                8888: "",
            },
        )


class PortsTest(unittest.TestCase):
    """What docker-compose.bridge.yaml publishes where the host network is not the computer's (Docker Desktop)."""

    def setUp(self):
        self.published = _published_ports(
            repository_files.read_repository_file("docker-compose.bridge.yaml")
        )

    def test_the_tcp_ports_of_the_network_files_domain_are_published(
        self,
    ):
        # 7447 + 100 * domain_id + index, for the 20 process indices of one machine (robot_ipc/SessionConfig.h
        # tcpPortRange()).
        domain = re.search(
            r"(?m)^domain_id:\s*(\d+)",
            repository_files.read_repository_file(
                "config/ipc/network.textproto"
            ),
        )
        domain_id = int(domain.group(1)) if domain else 0
        first = 7447 + 100 * domain_id
        ports = range(first, first + 20)
        self.assertEqual([p for p in ports if p not in self.published], [])
        self.assertRegex(
            repository_files.read_repository_file("docker-compose.bridge.yaml"),
            rf'"{first}-{first + 19}:{first}-{first + 19}/tcp"',
        )

    def test_rerun_vnc_and_jupyter_are_published(self):
        # Rerun's gRPC server and web viewer, noVNC and VNC, Jupyter.
        for port in (9876, 9090, 6080, 5901, 8888):
            self.assertIn(port, self.published)

    def test_the_mujoco_web_viewer_is_published_on_the_computers_loopback_only(
        self,
    ):
        # The robot process binds it on every interface of the container's bridge network (--web_viewer_address=0.0.0.0),
        # so the host side keeps it off the computer's own network.
        self.assertEqual(self.published.get(6090), 6090)
        self.assertEqual(
            _published_addresses(
                repository_files.read_repository_file(
                    "docker-compose.bridge.yaml"
                )
            ).get(6090),
            "127.0.0.1",
        )
        self.assertIn(6090, _devcontainer()["forwardPorts"])

    def test_the_ports_of_the_plotjuggler_display_and_of_zeromq_are_gone(self):
        self.assertEqual(_REMOVED_PORTS & set(self.published), set())
        self.assertEqual(
            _REMOVED_PORTS & set(_devcontainer()["forwardPorts"]), set()
        )

    def test_every_port_is_published_at_its_own_number(self):
        # The READMEs and the start-up banners name http://localhost:6080 and so on: a remapped port would break them.
        self.assertEqual(
            {c: h for c, h in self.published.items() if c != h}, {}
        )

    def test_the_ide_forwards_published_ports_and_labels_each(self):
        devcontainer = _devcontainer()
        forwarded = set(devcontainer["forwardPorts"])
        self.assertEqual(forwarded - set(self.published), set())
        self.assertEqual(
            {int(p) for p in devcontainer["portsAttributes"]}, forwarded
        )

    def test_every_forwarded_port_has_a_label(self):
        for port, attributes in _devcontainer()["portsAttributes"].items():
            with self.subTest(port=port):
                self.assertTrue(attributes.get("label", "").strip())


class DisplayTest(unittest.TestCase):
    def test_compose_the_ide_and_the_vnc_script_use_the_same_single_display(
        self,
    ):
        start_vnc = repository_files.read_repository_file(
            ".devcontainer/start_vnc.sh"
        )
        display = re.search(
            r'^VNC_DISPLAY="\$\{VNC_DISPLAY:-(:\d+)\}"$', start_vnc, re.M
        )
        assert display is not None
        self.assertEqual(len(re.findall(r"\bXvfb \$\{display\}", start_vnc)), 1)
        self.assertIn(
            'DISPLAY: "%s"' % display.group(1),
            repository_files.read_repository_file("docker-compose.yaml"),
        )
        self.assertEqual(
            _devcontainer()["containerEnv"]["DISPLAY"], display.group(1)
        )

    def test_an_argument_that_is_no_resolution_is_refused_before_anything_starts(
        self,
    ):
        script = repository_files.repository_file(".devcontainer/start_vnc.sh")
        for argument in ("1920", "wide"):
            with self.subTest(argument=argument):
                result = subprocess.run(
                    ["bash", script, argument],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("usage:", result.stderr)

    def test_the_shell_scripts_parse(self):
        for path in (
            ".devcontainer/start_vnc.sh",
            ".devcontainer/post_create.sh",
            ".devcontainer/shell_init.sh",
            "tools/ci_local.sh",
        ):
            with self.subTest(path=path):
                subprocess.run(
                    ["bash", "-n", repository_files.repository_file(path)],
                    check=True,
                )


def _load_openbox_layout() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(
        "openbox_layout",
        repository_files.repository_file(".devcontainer/openbox_layout.py"),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Rectangle = tuple[int, int, int, int]


def _overlap(a: Rectangle, b: Rectangle) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


class OpenboxLayoutTest(unittest.TestCase):
    def setUp(self):
        self.layout = _load_openbox_layout()

    def _panes(self, width: int, height: int) -> dict[str, Rectangle]:
        g = self.layout.layout(width, height)
        return {
            "viewer": (0, 0, g["left_w"], g["viewer_h"]),
            "gui": (0, g["gui_y"], g["left_w"], g["gui_h"]),
            "mujoco": (g["half_w"], 0, g["left_w"], g["pane_h"]),
        }

    def test_the_panes_lie_on_the_display_and_never_overlap(self):
        for width, height in (
            (1280, 720),
            (1920, 1080),
            (2560, 1440),
            (3840, 2160),
            (1280, 600),
        ):
            panes = self._panes(width, height)
            names = sorted(panes)
            for name in names:
                x, y, w, h = panes[name]
                with self.subTest(resolution=(width, height), pane=name):
                    self.assertGreater(w, 0)
                    self.assertGreater(h, 0)
                    self.assertLessEqual(x + w, width)
                    self.assertLessEqual(y + h, height)
            for i, first in enumerate(names):
                for second in names[i + 1 :]:
                    with self.subTest(
                        resolution=(width, height), panes=(first, second)
                    ):
                        self.assertFalse(_overlap(panes[first], panes[second]))

    def test_the_gui_keeps_its_minimum_height_and_the_viewer_gives_way(self):
        for width, height in ((1280, 600), (1920, 1080)):
            g = self.layout.layout(width, height)
            with self.subTest(resolution=(width, height)):
                self.assertGreaterEqual(g["gui_h"], self.layout.GUI_MIN_H)
                self.assertEqual(g["gui_y"] + g["gui_h"], g["pane_h"])

    def test_the_rules_place_the_three_windows_of_the_display(self):
        rules = self.layout.RULE_TEMPLATE.format(
            **self.layout.layout(1920, 1080)
        )
        titles = re.findall(r'<application title="\*([^*"]+)\*"', rules)
        self.assertEqual(titles, ["Rerun", "Robot Base Controller", "Mujoco"])
        self.assertNotRegex(rules.lower(), r"rviz|plotjuggler")

    def test_a_malformed_resolution_falls_back_to_the_default(self):
        self.assertEqual(
            self.layout.parse_resolution("2560x1440"), (2560, 1440)
        )
        default = (self.layout.DEFAULT_WIDTH, self.layout.DEFAULT_HEIGHT)
        for value in ("", "plotjuggler", "1920x1080x24", "x"):
            with self.subTest(value=value):
                self.assertEqual(self.layout.parse_resolution(value), default)

    def _run_main(
        self, rc_xml: str, resolution: str = "1920x1080"
    ) -> tuple[int, str]:
        """Runs openbox_layout.main() on `rc_xml` in a scratch HOME; its exit status and the rewritten rc.xml."""
        with tempfile.TemporaryDirectory() as home:
            rc_path = os.path.join(home, ".config", "openbox", "rc.xml")
            os.makedirs(os.path.dirname(rc_path))
            with open(rc_path, "w", encoding="utf-8") as f:
                f.write(rc_xml)
            output = io.StringIO()
            with mock.patch.dict(
                os.environ, {"HOME": home, "RESOLUTION": resolution}
            ):
                with contextlib.redirect_stdout(
                    output
                ), contextlib.redirect_stderr(output):
                    status = self.layout.main()
            with open(rc_path, encoding="utf-8") as f:
                return status, f.read()

    def test_main_adds_the_rules_to_the_applications_section(self):
        status, written = self._run_main(
            "<openbox_config>\n<applications>\n</applications>\n</openbox_config>\n"
        )
        self.assertEqual(status, 0)
        self.assertEqual(written.count("</applications>"), 1)
        self.assertLess(
            written.index('title="*Rerun*"'), written.index("</applications>")
        )

    def test_main_leaves_a_file_without_an_applications_section_alone(self):
        original = "<openbox_config>\n</openbox_config>\n"
        status, written = self._run_main(original)
        self.assertEqual(status, 1)
        self.assertEqual(written, original)


if __name__ == "__main__":
    unittest.main()
