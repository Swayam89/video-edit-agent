"""Exposes the local ClassCut instance (port 7861) through a free Pinggy SSH tunnel and prints the public URL.
Pinggy's free tier asks for an empty password, so this answers it with Enter. Usage: python deploy/public_tunnel.py"""
import os, pty, re, select, sys, time

PORT = sys.argv[1] if len(sys.argv) > 1 else "7861"
cmd = ["ssh", "-p", "443", "-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=30",
       "-t", f"-R0:127.0.0.1:{PORT}", "free.pinggy.io"]
pid, fd = pty.fork()
if pid == 0:
    os.execvp(cmd[0], cmd)
buf, shown = b"", set()
while True:
    r, _, _ = select.select([fd], [], [], 1.0)
    if not r:
        continue
    try:
        data = os.read(fd, 4096)
    except OSError:
        break
    if not data:
        break
    buf += data
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", buf.decode(errors="ignore"))  # strip terminal colour codes
    with open(os.environ.get("TUNNEL_LOG", "/tmp/classcut_tunnel.log"), "w") as lf:
        lf.write(text[-5000:])
    if "password:" in text.lower() and b"__answered__" not in buf:
        os.write(fd, b"\n")
        buf += b"__answered__"
    for url in re.findall(r"https://[a-z0-9.-]+\.(?:pinggy\.link|pinggy\.online|free\.pinggy\.io)", text):
        if url not in shown:
            shown.add(url)
            print("PUBLIC URL:", url, flush=True)
    if len(buf) > 200000:
        buf = buf[-20000:]
