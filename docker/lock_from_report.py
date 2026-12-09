"""Write the Linux lock from the `pip install --report` file made in the Docker build: one line per installed wheel,
with its sha256, so later installs get exactly these files. Usage: python docker/lock_from_report.py REPORT > LOCK
"""

import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
print("# Linux lock: the wheels installed in the Docker image, with hashes. Made in CI by docker/lock_from_report.py.")
print("# torch and torchvision are in docker/torch-cpu.txt.")
for item in sorted(report["install"], key=lambda i: i["metadata"]["name"].lower()):
    name, version = item["metadata"]["name"], item["metadata"]["version"]
    sha256 = item["download_info"]["archive_info"]["hashes"]["sha256"]
    print(f"{name}=={version} --hash=sha256:{sha256}")
