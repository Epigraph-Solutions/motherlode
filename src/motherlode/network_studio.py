# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""A local web page for drawing, checking and solving problems for
``bz_network.py``.

    motherlode [--port 8765] [--tab | --no-browser] [--home FOLDER]

Serves the page in ``pages/studio/`` on this machine only. Problems are saved as
``problems/<name>.json`` (see ``network_spec.py`` for what is in them) and
each solve gets a folder in ``runs/``: the problem, the log, ``result.json``
and the viewer pages. A solve is its own process (``network_solve.py``), so
it can be stopped, and a crash in it doesn't take the page down.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from motherlode import add_pit
from motherlode import mine_view
from motherlode import network_spec as ns
from motherlode import paths

STUDIO = paths.PAGES / "studio"
SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.,()+-]{0,79}\Z")
MAX_BODY = 8 << 20
load_lock = threading.Lock()


@lru_cache(maxsize=2)
def _load(name):
    return ns.load_pit(name)


def load_pit(name):
    with load_lock:  # so two requests don't read the same big file twice
        return _load(name)


class Refused(Exception):
    def __init__(self, message, status=400):
        self.status = status
        super().__init__(message)


def safe_name(name):
    name = str(name or "").strip()
    if not SAFE.match(name) or name.endswith("."):
        raise Refused("Use letters, digits, spaces and - _ . , ( ) + in the name (80 characters at most)")
    return name


# --------------------------------------------------------------------------
# Solving: one process at a time.


class Solver:
    def __init__(self):
        self.lock = threading.Condition()
        self.process, self.run, self.lines, self.status = None, None, [], "idle"

    def start(self, spec):
        with self.lock:
            if self.status == "running":
                raise Refused("A solve is already running. Stop it first.", 409)
            slug = re.sub(r"[^A-Za-z0-9_-]+", "-", str(spec.get("name") or "problem")).strip("-")[:40] or "problem"
            stamp = run = time.strftime("%Y%m%d-%H%M%S") + "_" + slug
            k = 1
            while (paths.runs() / run).exists():
                k += 1
                run = f"{stamp}-{k}"
            folder = paths.runs() / run
            folder.mkdir(parents=True)
            (folder / "problem.json").write_text(json.dumps(spec, indent=1))
            self.process = subprocess.Popen(
                paths.module_command("network_solve", folder / "problem.json", folder, "--events"),
                cwd=paths.home(), env={**os.environ, "MOTHERLODE_HOME": str(paths.home()), "PYTHONUNBUFFERED": "1"},
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                text=True, errors="replace", start_new_session=True)
            self.run, self.lines, self.status = run, [], "running"
            threading.Thread(target=self._follow, args=(self.process, folder), daemon=True).start()
            return run

    def _follow(self, process, folder):
        with open(folder / "log.txt", "w") as log:
            for line in process.stdout:
                line = line.rstrip("\n")
                if not line.startswith("@@"):
                    log.write(line + "\n")
                with self.lock:
                    self.lines.append(line)
                    self.lock.notify_all()
        code = process.wait()
        self._end_group(process)  # workers a failed solve may have left behind
        with self.lock:
            self.status = "stopped" if self.status == "stopping" else "done" if code == 0 else "failed"
            self.lock.notify_all()
        try:
            (folder / "status.txt").write_text(self.status)
        except OSError:
            pass

    @staticmethod
    def _end_group(process, sig=signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def stop(self):
        with self.lock:
            if self.status != "running":
                return
            self.status = "stopping"
            process = self.process
        self._end_group(process, signal.SIGTERM)
        threading.Timer(3.0, lambda: process.poll() is None and self._end_group(process)).start()

    def state(self):
        with self.lock:
            return dict(run=self.run, status=self.status, lines=len(self.lines))


solver = Solver()


def run_summary(folder):
    out = dict(run=folder.name, time=folder.stat().st_mtime, name=folder.name, value=None, bound=None, stage=None, pages=[])
    try:
        spec = json.loads((folder / "problem.json").read_text())
        out["name"] = spec.get("name") or folder.name
    except (OSError, ValueError):
        return None
    status = folder / "status.txt"
    out["status"] = status.read_text() if status.is_file() else (
        "running" if solver.run == folder.name and solver.status in ("running", "stopping") else "unfinished")
    try:
        stages = json.loads((folder / "result.json").read_text())["stages"]
        key = list(stages)[-1]
        out.update(stage=key, value=stages[key]["value"], bound=stages[key]["bound"])
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return out


# --------------------------------------------------------------------------
# HTTP.


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "Motherlode"

    def log_message(self, *args):
        pass

    # Only this machine's own page may talk to the server: the Host check
    # stops a hostile site pointing its name here, the Origin check stops it
    # posting here from another tab.
    def guard(self):
        port = self.server.server_address[1]
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host") not in allowed:
            raise Refused("Not a local address", 403)
        origin = self.headers.get("Origin")
        if origin is not None and origin not in {f"http://{a}" for a in allowed}:
            raise Refused("Not this page", 403)
        if self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"):
            raise Refused("Not this page", 403)

    def send(self, body, status=200, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def handle_request(self, routes, args):
        try:
            self.guard()
            path = urlsplit(self.path).path
            if path in routes:
                routes[path](args())
            elif self.command == "GET" and path.startswith("/studio/"):
                self.page_file(path)
            elif self.command == "GET" and path == "/mine":
                self.mine({k: v[0] for k, v in parse_qs(urlsplit(self.path).query).items()})
            elif self.command == "GET" and path.startswith("/runs/"):
                self.run_file(unquote(path))
            else:
                raise Refused("Not found", 404)
        except Refused as error:
            self.close_connection = True
            self.send(dict(error=str(error)), error.status)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, ns.FormulaError) as error:
            self.close_connection = True
            self.send(dict(error=str(error)), 400)
        except Exception as error:  # a bug, or a file that can't be read: say so
            import traceback

            traceback.print_exc()
            self.close_connection = True
            self.send(dict(error=f"{type(error).__name__}: {error}"), 500)

    def do_GET(self):
        query = lambda: {k: v[0] for k, v in parse_qs(urlsplit(self.path).query).items()}  # noqa: E731
        self.handle_request({
            "/": self.page, "/api/instances": self.instances, "/api/instance": self.instance,
            "/api/template": self.template, "/api/problems": self.problems, "/api/problem": self.problem,
            "/api/runs": self.runs, "/api/run": self.run_result, "/api/state": lambda q: self.send(solver.state()),
            "/api/events": self.events,
        }, query)

    def do_POST(self):
        if urlsplit(self.path).path == "/api/pit/upload":
            query = {k: v[0] for k, v in parse_qs(urlsplit(self.path).query).items()}
            self.handle_request({"/api/pit/upload": self.pit_upload}, lambda: query)
            return
        def body():
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                raise Refused("Expected JSON", 415)
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                raise Refused("Too large", 413)
            return json.loads(self.rfile.read(length))
        self.handle_request({
            "/api/save": self.save, "/api/formula": self.formula, "/api/check": self.check,
            "/api/solve": self.solve, "/api/window": self.window, "/api/stop": lambda b: (solver.stop(), self.send(solver.state())),
            "/api/pit/add": self.pit_add, "/api/pit/cancel": lambda b: (add_pit.cancel(b.get("upload")), self.send({})),
        }, body)

    # ----------------------------------------------------------------

    def page(self, _):
        self.send((STUDIO / "index.html").read_bytes(), kind="text/html; charset=utf-8")

    def page_file(self, path):
        """A script, style sheet or picture of the page."""
        name = path.removeprefix("/studio/")
        kind = {"js": "text/javascript", "css": "text/css", "png": "image/png"}.get(name.rsplit(".", 1)[-1])
        if kind is None or not re.match(r"[a-z]+\.[a-z]+\Z", name) or not (STUDIO / name).is_file():
            raise Refused("Not found", 404)
        self.send((STUDIO / name).read_bytes(), kind=kind if name.endswith(".png") else f"{kind}; charset=utf-8")

    def instances(self, _):
        self.send(dict(instances=ns.list_instances(), functions=ns.FUNCTIONS, data=str(paths.minelib_data()),
                       windows=self.server.windows))

    def mine(self, q):
        """The 3D view of a pit as it is, before any solve: ``instance``, and
        the problem's block ``fields``, ``grade`` formula and its ``label``."""
        pit = load_pit(q.get("instance"))
        page = mine_view.page(pit, json.loads(q.get("fields") or "[]"), q.get("grade"), q.get("label"))
        self.send(page.encode(), kind="text/html; charset=utf-8")

    def window(self, b):
        """Open one of the 3D views in a window of its own."""
        path = str(b.get("path") or "")
        if not self.server.windows or not path.startswith(("/mine?", "/runs/")):
            raise Refused("Can't open that in a window")
        open_page(f"http://127.0.0.1:{self.server.server_address[1]}{path}")
        self.send({})

    def instance(self, q):
        self.send(ns.describe_pit(load_pit(q.get("name"))))

    def pit_upload(self, q):
        """One file of a pit being added, as the request's body."""
        if self.headers.get("Content-Type", "") != "application/octet-stream":
            raise Refused("Expected a file", 415)
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise Refused(f"{q.get('file')} is empty")
        add_pit.receive(q.get("upload"), q.get("file"), self.rfile, length)
        self.send({})

    def pit_add(self, b):
        out = add_pit.finish(b.get("upload"), safe_name(b.get("name")))
        with load_lock:
            _load.cache_clear()
        self.send(out)

    def template(self, q):
        kind = q.get("kind", "plain")
        if kind not in ns.TEMPLATES:
            raise Refused("No such template")
        self.send(ns.TEMPLATES[kind](load_pit(q.get("instance"))))

    def problems(self, _):
        files = sorted(paths.problems().glob("*.json"), key=lambda f: -f.stat().st_mtime) if paths.problems().is_dir() else []
        self.send(dict(problems=[dict(name=f.stem, time=f.stat().st_mtime) for f in files]))

    def problem(self, q):
        path = paths.problems() / f"{safe_name(q.get('name'))}.json"
        if not path.is_file():
            raise Refused("No such problem", 404)
        spec = json.loads(path.read_text())
        ns.check_shape(spec)
        self.send(spec)

    def save(self, b):
        name, spec = safe_name(b.get("name")), b.get("problem")
        ns.check_shape(spec)
        path = paths.problems() / f"{name}.json"
        if path.exists() and not b.get("overwrite"):
            raise Refused("exists", 409)
        paths.problems().mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
        tmp.replace(path)
        self.send(dict(name=name))

    def formula(self, b):
        spec = b.get("problem")
        ns.check_shape(spec)
        pit = load_pit(spec["pit"].get("instance"))
        formulas = ns.Formulas(pit, spec["pit"].get("fields") or [])
        try:
            self.send(formulas.preview(b.get("formula")))
        except ns.FormulaError as error:
            self.send(dict(kind="error", message=str(error)))

    def check(self, spec):
        ns.check_shape(spec)
        pit = load_pit(spec["pit"].get("instance"))
        problem, issues, numbers = ns.compile_problem(spec, pit)
        self.send(dict(issues=list(issues), numbers=numbers, size=ns.problem_size(problem), sources=problem.sources))

    def solve(self, spec):
        ns.check_shape(spec)
        _, issues, _ = ns.compile_problem(spec, load_pit(spec["pit"].get("instance")))
        if issues.errors:
            raise Refused("Fix the errors first: " + issues.errors[0]["message"])
        self.send(dict(run=solver.start(spec)))

    def runs(self, _):
        folders = sorted((f for f in paths.runs().iterdir() if f.is_dir()), key=lambda f: f.name, reverse=True) if paths.runs().is_dir() else []
        self.send(dict(runs=[s for s in map(run_summary, folders[:60]) if s]))

    def run_folder(self, name):
        name = safe_name(name)
        folder = paths.runs() / name
        if not folder.is_dir():
            raise Refused("No such run", 404)
        return folder

    def run_result(self, q):
        folder = self.run_folder(q.get("run"))
        out = dict(run=folder.name, problem=json.loads((folder / "problem.json").read_text()), result=None, log="")
        if (folder / "result.json").is_file():
            out["result"] = json.loads((folder / "result.json").read_text())
        if (folder / "log.txt").is_file():
            out["log"] = (folder / "log.txt").read_text(errors="replace")[-400_000:]
        self.send(out)

    def run_file(self, path):
        parts = path.strip("/").split("/")
        if len(parts) != 3 or parts[2] not in ("lp.html", "schedule.html", "builds.html", "log.txt", "result.json", "problem.json"):
            raise Refused("Not found", 404)
        file = self.run_folder(parts[1]) / parts[2]
        if not file.is_file():
            raise Refused("Not found", 404)
        kind = {"html": "text/html", "txt": "text/plain", "json": "application/json"}[parts[2].rsplit(".", 1)[1]]
        self.send(file.read_bytes(), kind=f"{kind}; charset=utf-8")

    def events(self, q):
        """The running (or last) solve's output as server-sent events."""
        sent, run = int(q.get("from", 0)), q.get("run")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        while True:
            with solver.lock:
                if solver.run != run:
                    lines, status = [], "gone"
                else:
                    if len(solver.lines) <= sent and solver.status in ("running", "stopping"):
                        solver.lock.wait(10)
                    lines, status = solver.lines[sent:], solver.status
            sent += len(lines)
            data = json.dumps(dict(lines=lines, status=status, next=sent))
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()
            if status not in ("running", "stopping"):
                return


class Server(ThreadingHTTPServer):
    daemon_threads = True
    windows = False  # whether pages open in windows of their own


def app_browser():
    """A browser that can show a page in a window of its own (``--app``): one
    built on Chromium. None if there is none."""
    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable",
                 "microsoft-edge", "brave-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    # Windows and macOS don't put them on the PATH.
    if sys.platform == "darwin":
        places = [f"/Applications/{n}.app/Contents/MacOS/{n}"
                  for n in ("Google Chrome", "Chromium", "Microsoft Edge", "Brave Browser")]
    elif sys.platform == "win32":
        roots = [os.environ.get(v) for v in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
        places = [os.path.join(root, *p) for root in roots if root
                  for p in (("Google", "Chrome", "Application", "chrome.exe"),
                            ("Microsoft", "Edge", "Application", "msedge.exe"))]
    else:
        places = []
    return next((p for p in places if os.path.isfile(p)), None)


def open_page(url, tab=False):
    """Show the page in a window without tabs or an address bar if a browser
    here can, else (or with ``tab``) in a tab of the usual browser."""
    browser = None if tab else app_browser()
    if browser:
        try:
            # In its own session, so Ctrl+C here leaves the browser running.
            subprocess.Popen([browser, f"--app={url}"], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            return
        except OSError:
            pass
    webbrowser.open(url)


def serve(port=8765, browser=True, tab=False):
    """Serve the studio until Ctrl+C."""
    paths.minelib_data().mkdir(parents=True, exist_ok=True)
    server = Server(("127.0.0.1", port), Handler)
    server.windows = browser and not tab and app_browser() is not None
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Motherlode: {url}  (Ctrl+C to quit)")
    print(f"Mines, problems and results are in {paths.home()}")
    if browser:
        threading.Timer(0.3, open_page, (url, tab)).start()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        process = solver.process
        if process is not None and process.poll() is None:
            solver._end_group(process)

