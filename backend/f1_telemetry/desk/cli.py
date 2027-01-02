import argparse
import json


def main():
    parser = argparse.ArgumentParser(description="Apex race workstation")
    subs = parser.add_subparsers(dest="action", required=True)
    serve = subs.add_parser("serve")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--container", action="store_true")
    subs.add_parser("replay")
    subs.add_parser("live")
    subs.add_parser("refresh")
    archive = subs.add_parser("import-session")
    archive.add_argument("key", type=int)
    test = subs.add_parser("evaluate")
    test.add_argument("--first", type=int, default=2024)
    args = parser.parse_args()
    if args.action == "serve":
        import uvicorn

        uvicorn.run(
            "f1_telemetry.desk.api:app",
            host="0.0.0.0" if args.container else "127.0.0.1",
            port=args.port,
        )
    elif args.action == "replay":
        from .replay import replay

        print(json.dumps(replay(), indent=2))
    elif args.action == "live":
        from .live import record

        record()
    elif args.action == "refresh":
        from .feeds import refresh

        print(json.dumps(refresh(), indent=2))
    elif args.action == "import-session":
        from .sessions import update_session

        print(update_session(args.key))
    else:
        from .audit import evaluate

        print(json.dumps(evaluate(args.first), indent=2))
