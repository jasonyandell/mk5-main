# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""scripts/cpu-slot: the fixed three-slot mode and its fairness (#169), and the load mode
that admits by busy cores (#173). Every test uses its own temporary slot directory
(MK5_CPU_SLOT_DIR); the real /tmp/mk5-cpu-slots is never touched. The load-mode tests set
the busy cores through MK5_CPU_SLOT_BUSY_FILE, never the real machine's. Runs under plain unittest."""

import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "cpu-slot"
JOB = """
import sys, time
from pathlib import Path

marker = Path(sys.argv[1])
marker.touch()
while marker.parent.exists() and not marker.with_suffix('.release').exists():
    time.sleep(0.02)
"""


class Slots:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "slots"
        # The scheduler records the command on a single line before the owner.
        self.job = Path(self.tmp.name) / "job.py"
        self.job.write_text(JOB)
        self.deadline = time.monotonic() + 60
        self.procs = {}
        self.addCleanup(self.reap)

    def reap(self):
        for name, p in self.procs.items():
            self.marker(name).with_suffix(".release").touch()
            if p.poll() is None:
                p.terminate()
        for p in self.procs.values():
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            p.stderr.close()

    def marker(self, name):
        return Path(self.tmp.name) / name

    def remaining(self):
        left = self.deadline - time.monotonic()
        self.assertGreater(left, 0, "test deadline expired")
        return left

    def finish(self, name, expected=0):
        self.marker(name).with_suffix(".release").touch()
        p = self.procs[name]
        status = p.wait(timeout=self.remaining())
        if status != expected:
            self.fail(f"{name} exited {status}, expected {expected}: {p.stderr.read()}")

    env = {"MK5_CPU_SLOTS": "3"}  # the fixed mode, as before #173

    def slot(self, *flags, name, cwd=None, cmd=None, env=None):
        """Launch cpu-slot; the job creates a marker in `name` when it starts."""
        env = {**os.environ, "MK5_CPU_SLOT_DIR": str(self.dir), **self.env, **(env or {})}
        job = cmd or [sys.executable, str(self.job), str(self.marker(name))]
        p = subprocess.Popen([sys.executable, str(SCRIPT), *flags, "--", *job], env=env, cwd=cwd,
                             stderr=subprocess.PIPE, text=True)
        self.procs[name] = p
        return p

    def started(self, *names):
        for name in names:
            while not self.marker(name).exists():
                p = self.procs[name]
                if p.poll() is not None:
                    self.fail(f"{name} exited before starting: {p.stderr.read()}")
                if time.monotonic() >= self.deadline:
                    self.fail(f"waiting for {name} to start")
                time.sleep(0.02)

    def queued(self, name):
        # Registration follows a failed admission. Match this process, since
        # a killed waiter's file may still be present until the next sweep.
        p = self.procs[name]
        while not any((self.dir / "waiters").glob(f"*-{p.pid}")):
            self.assertFalse(self.marker(name).exists(), f"{name} started instead of queuing")
            if p.poll() is not None:
                self.fail(f"{name} exited before queuing: {p.stderr.read()}")
            self.remaining()
            time.sleep(0.02)
        self.assertFalse(self.marker(name).exists())

    def wins(self, winner, loser):
        while not self.marker(winner).exists():
            self.assertFalse(self.marker(loser).exists(), f"{loser} went before {winner}")
            self.remaining()
            time.sleep(0.02)
        self.assertFalse(self.marker(loser).exists())
        self.finish(winner)
        self.started(loser)
        self.finish(loser)
        self.assertEqual(list((self.dir / "waiters").iterdir()), [])

    def old_holder(self, count, note):
        self.dir.mkdir()
        self.old_files = []
        for i in range(count):
            slot = (self.dir / f"slot-{i}").open("w")
            self.old_files.append(slot)
            self.addCleanup(slot.close)
            fcntl.flock(slot, fcntl.LOCK_EX)
            slot.write(note)
            slot.flush()


class FixedModeTest(Slots, unittest.TestCase):
    """--slots 3: the old script's rules, unchanged."""

    def contest(self, challenger):
        for name in ("a1", "a2", "b1"):
            self.slot("--owner", name[0], name=name)
        self.started("a1", "a2", "b1")
        self.slot("--owner", "a", name="a3")
        self.queued("a3")
        self.slot("--owner", challenger[0], name=challenger)
        self.queued(challenger)
        self.finish("b1")
        self.wins(challenger, "a3")
        self.finish("a1")
        self.finish("a2")

    def test_cap_with_a_waiter_present(self):
        self.contest("c1")

    def test_third_slot_taken_when_nobody_waits(self):
        for name in ("a1", "a2", "a3"):
            self.slot("--owner", "a", name=name)
        self.started("a1", "a2", "a3")

    def test_exclusive_holds_everything_and_blocks_newcomers(self):
        self.slot("--owner", "b", name="b1")
        self.started("b1")
        e = self.slot("--exclusive", "wall-clock confirmation", "--owner", "e", name="e")
        self.queued("e")
        self.slot("--owner", "c", name="c1")
        self.queued("c1")
        self.finish("b1")
        self.started("e")
        for i in range(3):
            with (self.dir / f"slot-{i}").open() as slot:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.wins("e", "c1")
        self.assertIn("wall-clock confirmation", e.stderr.read())

    def test_exclusive_needs_a_reason(self):
        for i, reason in enumerate(("", "   ")):
            p = self.slot("--exclusive", reason, name=f"x{i}")
            p.wait(timeout=self.remaining())
            self.assertEqual(p.returncode, 2)
            self.assertIn("reason", p.stderr.read())

    def test_killed_waiter_does_not_block(self):
        for name in ("b1", "b2", "b3"):
            self.slot("--owner", "b", name=name)
        self.started("b1", "b2", "b3")
        e = self.slot("--exclusive", "will be killed", "--owner", "e", name="e")
        self.queued("e")
        e.kill()
        self.finish("e", -signal.SIGKILL)
        waiters = self.dir / "waiters"
        self.assertEqual(len(list(waiters.iterdir())), 1)
        self.finish("b1")
        self.slot("--owner", "c", name="c1")
        self.started("c1")
        self.assertEqual(list(waiters.iterdir()), [])

    def test_owner_override_and_default(self):
        self.contest("b2")
        # The default owner is the worktree root of the cwd, whatever subdirectory we are in.
        root = Path(self.tmp.name) / "tree"
        (root / "sub").mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        p = self.slot(name="d", cwd=root / "sub",
                      cmd=["sh", "-c", f"cat {self.dir}/slot-* > {self.tmp.name}/slotfiles"])
        p.wait(timeout=self.remaining())
        self.assertIn(f"owner {root.resolve()}", (Path(self.tmp.name) / "slotfiles").read_text())
        p = self.slot("--owner", "my tag", name="override",
                      cmd=["sh", "-c", f"cat {self.dir}/slot-* > {self.tmp.name}/slotfiles"])
        p.wait(timeout=self.remaining())
        self.assertIn("owner my tag", (Path(self.tmp.name) / "slotfiles").read_text())

    def test_old_holder_unaffected(self):
        # A holder from the old script: just a flock on slot-0 with one line of text.
        self.old_holder(1, "1 old job\n")
        self.slot("--owner", "a", name="a1")
        self.started("a1")
        self.finish("a1")


class LoadModeTest(Slots, unittest.TestCase):
    """The default mode: a job starts when busy cores + young jobs' threads + its own fit."""

    def setUp(self):
        super().setUp()
        self.busy = Path(self.tmp.name) / "busy"
        self.busy.write_text("0")
        self.env = {"MK5_CPU_SLOTS": "", "MK5_CPU_SLOT_BUSY_FILE": str(self.busy)}

    def set_busy(self, value):
        # Readers must see either complete sample, never a truncated file.
        sample = self.busy.with_suffix(".new")
        sample.write_text(value)
        sample.replace(self.busy)

    def test_admits_by_threads_until_the_cores_are_spoken_for(self):
        for name in ("a1", "a2", "a3"):
            self.slot("--cores", "10", "--threads", "3", "--owner", "a", name=name)
        self.started("a1", "a2", "a3")
        # Six measured cores leave too little room for five more, even if
        # every holder has aged out of the scheduler's startup window.
        self.set_busy("6")
        self.slot("--cores", "10", "--threads", "5", "--owner", "a", name="a4")
        self.queued("a4")
        self.finish("a1")
        self.finish("a2")
        self.set_busy("0")
        self.started("a4")

    def test_a_busy_machine_holds_new_jobs_and_frees_them_when_it_quiets(self):
        self.busy.write_text("9.5")
        self.slot("--cores", "10", "--threads", "1", "--owner", "a", name="a")
        self.started("a")
        self.slot("--cores", "10", "--threads", "1", "--owner", "b", name="b")
        self.queued("b")
        self.set_busy("4")
        self.started("b")

    def test_a_waiting_owner_that_holds_less_goes_first(self):
        # A has two threads. B needs three, so a one-thread newcomer
        # from A must leave the spare cores for B. Neither can win a race
        # simply by polling first. Model an established holder (no startup
        # charge) and include its two threads in the busy sample.
        self.old_holder(1, "1 established job\nowner a\nthreads 2\n")
        self.set_busy("2")
        self.slot("--cores", "4", "--threads", "3", "--owner", "b", name="b1")
        self.queued("b1")
        self.slot("--cores", "4", "--threads", "1", "--owner", "a", name="a3")
        self.queued("a3")
        self.set_busy("1")
        self.wins("b1", "a3")

    def test_old_script_holders_keep_their_lanes_and_their_exclusive_runs(self):
        self.old_holder(3, "1 old job EXCLUSIVE: quiet please\nowner x\n")
        self.slot("--cores", "8", "--owner", "a", name="legacy")
        self.queued("legacy")
        for slot in self.old_files:
            slot.close()
        self.started("legacy")
        self.finish("legacy")
        # The load mode takes the highest free slot, leaving slot-0..2 to the old script.
        p = self.slot("--cores", "8", "--owner", "a", name="a",
                      cmd=["sh", "-c", f"grep -l \"^$PPID \" {self.dir}/slot-* > {self.tmp.name}/mine"])
        self.assertEqual(p.wait(timeout=self.remaining()), 0)
        self.assertEqual((Path(self.tmp.name) / "mine").read_text().strip(), f"{self.dir}/slot-7")

    def test_exclusive_holds_every_core_slot(self):
        probe = ("import fcntl,os,sys\n"
                 "busy=0\n"
                 "for i in range(5):\n"
                 "    fd=os.open(os.path.join(sys.argv[1],f'slot-{i}'),os.O_RDWR)\n"
                 "    try: fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)\n"
                 "    except BlockingIOError: busy+=1\n"
                 "open(sys.argv[2],'w').write(str(busy)+' '+os.environ['MK5_CPU_SLOT_EXCLUSIVE'])\n")
        e = self.slot("--cores", "5", "--exclusive", "timing", name="e",
                      cmd=[sys.executable, "-c", probe, str(self.dir), f"{self.tmp.name}/e"])
        self.assertEqual(e.wait(timeout=self.remaining()), 0)
        self.assertEqual((Path(self.tmp.name) / "e").read_text(), "5 1")

    def test_cost_is_reported_and_appended(self):
        cost = Path(self.tmp.name) / "cost.jsonl"
        job = [sys.executable, "-c", "import os; s=sum(range(3*10**6)); print(os.environ['MK5_CPU_SLOT_EXCLUSIVE'])"]
        p = subprocess.Popen([sys.executable, str(SCRIPT), "--threads", "1", "--", *job],
                             env={**os.environ, "MK5_CPU_SLOT_DIR": str(self.dir), **self.env,
                                  "MK5_CPU_SLOT_COST": str(cost)},
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err = p.communicate(timeout=self.remaining())
        self.assertEqual(p.returncode, 0)
        self.assertEqual(out.strip(), "0")
        self.assertIn("cpu-slot: cost wall", err)
        rec = json.loads(cost.read_text())
        self.assertEqual((rec["exit"], rec["threads"], rec["exclusive"]), (0, 1, False))
        self.assertGreater(rec["cpu_s"], 0)
        if sys.platform == "darwin":
            self.assertGreater(rec["self_instructions"], 10**7)

    def test_the_real_machine_is_read(self):
        # No stand-in: the second job waits for half a second of real CPU ticks, then fits in 64 cores.
        env = {"MK5_CPU_SLOT_BUSY_FILE": ""}
        self.slot("--cores", "64", name="a", env=env)
        self.started("a")
        self.slot("--cores", "64", name="b", env=env)
        self.started("b")

    def test_exit_status_and_timeout(self):
        p = self.slot("--timeout", "1", name="t")
        self.assertEqual(p.wait(timeout=self.remaining()), 124)
        p = self.slot(name="x", cmd=[sys.executable, "-c", "raise SystemExit(7)"])
        self.assertEqual(p.wait(timeout=self.remaining()), 7)

    # A wrapper (like `/usr/bin/time -l`) that starts the real job, writes its pid and waits on
    # it. Before #249 the cap ended the wrapper and left the job running.
    WRAPPER = ("import subprocess,sys; p=subprocess.Popen(['sleep','60']); "
               "open(sys.argv[1],'w').write(str(p.pid)); p.wait()")

    def grandchild(self, name):
        f = Path(self.tmp.name) / name
        while not (f.exists() and f.read_text()):
            self.remaining()
            time.sleep(0.02)
        return int(f.read_text())

    def gone(self, pid):
        while time.monotonic() < self.deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            time.sleep(0.05)
        os.kill(pid, signal.SIGKILL)
        return False

    def test_timeout_reaches_the_job_behind_a_wrapper(self):
        f = str(Path(self.tmp.name) / "gc")
        # The cap leaves the wrapper time to start on a loaded machine.
        p = self.slot("--timeout", "3", name="gc", cmd=[sys.executable, "-c", self.WRAPPER, f])
        pid = self.grandchild("gc")
        self.assertEqual(p.wait(timeout=self.remaining()), 124)
        self.assertTrue(self.gone(pid), "the wrapped job outlived the cap")

    def test_interrupting_cpu_slot_interrupts_the_job(self):
        f = str(Path(self.tmp.name) / "gi")
        p = self.slot(name="gi", cmd=[sys.executable, "-c", self.WRAPPER, f])
        pid = self.grandchild("gi")
        p.send_signal(signal.SIGINT)
        p.wait(timeout=self.remaining())
        self.assertTrue(self.gone(pid), "the job outlived an interrupt of cpu-slot")


if __name__ == "__main__":
    unittest.main()
