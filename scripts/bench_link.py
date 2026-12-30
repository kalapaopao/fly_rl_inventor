"""Local TCP echo for a desktop software test bench."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import json
import socket

HOST = "127.0.0.1"
MAX_LINE = 256


def receive_line(connection):
    with connection.makefile("rb") as stream:
        line = stream.readline(MAX_LINE + 1)
    if not line.endswith(b"\n") or len(line) > MAX_LINE:
        raise ValueError("missing newline or oversized message")
    return json.loads(line)


def send(connection, message):
    connection.sendall(json.dumps(message).encode("ascii") + b"\n")


def serve(port, silence):
    with socket.create_server((HOST, port)) as server:
        print(f"READY {server.getsockname()[1]}", flush=True)
        connection, _ = server.accept()
        with connection:
            connection.settimeout(2)
            message = receive_line(connection)
            if not isinstance(message, dict) or set(message) != {"seq"} or type(message["seq"]) is not int:
                raise ValueError("expected an integer test sequence")
            if silence:
                connection.recv(1)
            else:
                send(connection, {"ack": message["seq"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("upper", "lower"))
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--silence", action="store_true", help="lower accepts a message and omits its reply")
    args = parser.parse_args()
    try:
        if args.role == "lower":
            serve(args.port, args.silence)
        else:
            with socket.create_connection((HOST, args.port), timeout=1) as connection:
                send(connection, {"seq": 7})
                if receive_line(connection) != {"ack": 7}:
                    raise ValueError("wrong acknowledgement")
            print("ACK 7")
    except TimeoutError:
        parser.exit(2, "TIMEOUT\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"ERROR {exc}\n")


if __name__ == "__main__":
    main()
