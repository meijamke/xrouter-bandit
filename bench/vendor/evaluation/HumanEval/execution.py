import sys
import subprocess

from typing import Dict


# WARNING
# This program exists to execute untrusted model-generated code. Although
# it is highly unlikely that model-generated code will do something overtly
# malicious in response to this test suite, model-generated code may act
# destructively due to a lack of model capability or alignment.
# Users are strongly encouraged to sandbox this evaluation suite so that it
# does not perform destructive actions on their host or network. For more
# information on how OpenAI sandboxes its code, see the accompanying paper.
# Once you have read this disclaimer and taken appropriate precautions,
# uncomment the 58 line and proceed at your own risk

# The model-generated program is run in a separate subprocess so that the
# timeout can be enforced portably via subprocess.run(timeout=...). The
# previous implementation used multiprocessing.Process plus the UNIX-only
# signal.setitimer/signal.SIGALRM, which raised AttributeError on Windows and
# made every sample score as incorrect there.
_WORKER_SOURCE = r'''
import sys
import io
import os
import tempfile
import contextlib
import faulthandler
import platform


class WriteOnlyStringIO(io.StringIO):
    # StringIO that throws an exception when it is read from.
    def read(self, *args, **kwargs):
        raise IOError

    def readline(self, *args, **kwargs):
        raise IOError

    def readlines(self, *args, **kwargs):
        raise IOError

    def readable(self, *args, **kwargs):
        return False


class redirect_stdin(contextlib._RedirectStream):  # type: ignore
    _stream = "stdin"


@contextlib.contextmanager
def swallow_io():
    stream = WriteOnlyStringIO()
    with contextlib.redirect_stdout(stream):
        with contextlib.redirect_stderr(stream):
            with redirect_stdin(stream):
                yield


@contextlib.contextmanager
def chdir(root):
    if root == ".":
        yield
        return
    cwd = os.getcwd()
    os.chdir(root)
    try:
        yield
    except BaseException as exc:
        raise exc
    finally:
        os.chdir(cwd)


@contextlib.contextmanager
def create_tempdir():
    with tempfile.TemporaryDirectory() as dirname:
        with chdir(dirname):
            yield dirname


def reliability_guard(maximum_memory_bytes=None):
    # Disables various destructive functions and prevents the generated code
    # from interfering with the test (fork bomb, killing processes, removing
    # files, etc.). This is NOT a security sandbox.
    if maximum_memory_bytes is not None:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
        resource.setrlimit(resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes))
        if not platform.uname().system == "Darwin":
            resource.setrlimit(resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes))

    faulthandler.disable()

    import builtins
    builtins.exit = None
    builtins.quit = None
    builtins.help = None

    os.environ["OMP_NUM_THREADS"] = "1"

    os.kill = None
    os.system = None
    os.putenv = None
    os.remove = None
    os.removedirs = None
    os.rmdir = None
    os.fchdir = None
    os.setuid = None
    os.fork = None
    os.forkpty = None
    os.killpg = None
    os.rename = None
    os.renames = None
    os.truncate = None
    os.replace = None
    os.unlink = None
    os.fchmod = None
    os.fchown = None
    os.chmod = None
    os.chown = None
    os.chroot = None
    os.fchdir = None
    os.lchflags = None
    os.lchmod = None
    os.lchown = None
    os.getcwd = None
    os.chdir = None

    import shutil
    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None

    import subprocess
    subprocess.Popen = None  # type: ignore

    sys.modules["ipdb"] = None
    sys.modules["joblib"] = None
    sys.modules["resource"] = None
    sys.modules["psutil"] = None
    sys.modules["tkinter"] = None


def run_solution(solution):
    with create_tempdir():
        # These system calls are needed when cleaning up tempdir.
        import os
        import shutil
        rmtree = shutil.rmtree
        rmdir = os.rmdir
        chdir = os.chdir

        try:
            # Windows: a fresh subprocess imports numpy for the first time here, and
            # numpy's import calls os.putenv. reliability_guard() sets os.putenv = None,
            # so numpy must be imported before the guard disables it.
            try:
                import numpy  # noqa: F401
            except Exception:
                pass
            # Disable functionalities that can make destructive changes to the test.
            reliability_guard()

            try:
                exec_globals = {}
                with swallow_io():
                    exec(solution, exec_globals)
                result = "passed"
            except BaseException as e:
                result = "failed: {0}".format(e)
        finally:
            # Needed for cleaning up.
            shutil.rmtree = rmtree
            os.rmdir = rmdir
            os.chdir = chdir

    return result


def main():
    try:
        solution = sys.stdin.buffer.read().decode("utf-8")
        result = run_solution(solution)
    except BaseException as e:
        result = "failed: {0}".format(e)
    sys.stdout.buffer.write((result + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
'''


def check_correctness(task_id: int,
                      completion_id: int,
                      solution: str,
                      time_out: float,
                      ) -> Dict:
    """
    Evaluates the functional correctness of a completion by running the test
    suite provided in the problem.

    :param completion_id: an optional completion ID so we can match
        the results later even if execution finishes asynchronously.
    """

    try:
        proc = subprocess.run(
            [sys.executable, "-c", _WORKER_SOURCE],
            input=solution,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=time_out,
        )
        result = (proc.stdout or "").strip()
        if not result:
            stderr = (proc.stderr or "").strip()
            if stderr:
                result = stderr.splitlines()[-1]
            else:
                result = "failed: worker exited with code {0}".format(proc.returncode)
    except subprocess.TimeoutExpired:
        result = "timed out"

    return dict(
        task_id=task_id,
        completion_id=completion_id,
        passed=result == "passed",
        result=result,
        solution=solution
    )
