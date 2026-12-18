# -*- coding: utf-8 -*-
"""评测期间的干扰探测：每 5 分钟 SSH 2 台 Mac（jiuwen/synco），查负载 + 活跃进程，记录到 bench/logs/interference.md。

用法：python probe_interference.py --hours 6   （自跑 6 小时后退出，配合评测 周六日 00:00→6:00）
"""
import argparse
import os
import time
from datetime import datetime
from pathlib import Path

import paramiko

def _load_env(name):
    """读环境变量或 bench/.env 里的一个值（不进 git）。"""
    v = os.environ.get(name, "").strip()
    if v:
        return v
    env_file = Path(__file__).resolve().parent / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip()
    return ""


NODES = [
    ("jiuwen", _load_env("JIUWEN_SSH_HOST"), _load_env("JIUWEN_SSH_USER"), _load_env("JIUWEN_SSH_PWD")),
    ("synco", _load_env("SYNCO_SSH_HOST"), _load_env("SYNCO_SSH_USER"), _load_env("SYNCO_SSH_PWD")),
]
LOG = Path(__file__).resolve().parent / "logs" / "interference.md"


def probe_node(name, host, user, pwd):
    try:
        cli = paramiko.SSHClient()
        cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        cli.connect(host, username=user, password=pwd, timeout=10)

        def run(cmd, t=12):
            i, o, e = cli.exec_command(cmd, timeout=t)
            return (o.read().decode("utf-8", "ignore") + e.read().decode("utf-8", "ignore")).strip()

        load = run("uptime | awk -F'load averages:' '{print $2}'").strip()
        # 活跃的非系统进程（CPU% 排序前 4，排除允许关键词）
        procs = run(
            "ps aux | sort -nrk 3 | head -8 | awk '{printf \"%s%% %s;\", $3, $11}'")
        cli.close()
        return load, procs
    except Exception as e:
        return "不可达", f"{type(e).__name__}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--interval", type=int, default=300)
    args = ap.parse_args()

    LOG.parent.mkdir(parents=True, exist_ok=True)
    end = time.time() + args.hours * 3600
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"\n--- 干扰探测开始 {datetime.now():%Y-%m-%d %H:%M:%S} "
                f"（每 {args.interval}s 一次，共 {args.hours}h）---\n")
        while time.time() < end:
            now = datetime.now().strftime("%H:%M:%S")
            line = [now]
            for name, host, user, pwd in NODES:
                load, procs = probe_node(name, host, user, pwd)
                line.append(f"{name}({load}) [{procs}]")
            f.write("  ".join(line) + "\n")
            f.flush()
            time.sleep(args.interval)
        f.write(f"--- 干扰探测结束 {datetime.now():%Y-%m-%d %H:%M:%S} ---\n")
    print("干扰探测结束")


if __name__ == "__main__":
    main()
