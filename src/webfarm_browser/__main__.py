"""Run the WebFARM Browser server: ``python -m webfarm_browser [--port 8000]``.

Binds to 127.0.0.1 only; reach it remotely through an SSH tunnel.
"""
import argparse
import os
import secrets

import uvicorn

from webfarm_browser.server import create_app


def main():
    parser = argparse.ArgumentParser(description='WebFARM Browser server')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--home', default=os.environ.get('WEBFARM_HOME', '~/.webfarm'))
    parser.add_argument('--no-live', action='store_true', help='replay only: do not load the live agent (no GPU)')
    args = parser.parse_args()
    token = os.environ.get('WEBFARM_TOKEN') or secrets.token_urlsafe(24)
    app = create_app(home=args.home, token=token, live=not args.no_live)
    print(f'WebFARM Browser: open http://127.0.0.1:{args.port}/?token={token}', flush=True)
    print(f'  (UI dev server: NUXT_PUBLIC_API_BASE=http://127.0.0.1:{args.port} npm run dev, then '
          f'http://localhost:3000/?token={token})', flush=True)
    uvicorn.run(app, host='127.0.0.1', port=args.port, log_level='info')


if __name__ == '__main__':
    main()
