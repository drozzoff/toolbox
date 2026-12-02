import sys
import json
import subprocess
import os


target = sys.argv[1]

with open("containers/docker-bake.json", encoding = "utf-8") as file:
    config = json.load(file)

args = config["target"][target]["args"]
revision = {
	"amd-pyopencl": 1, 
	"nvidia-cupy": 1,
	"amd-cupy": 1
	}[target]
tag = (
    f"drozzoff/xsuite-toolbox:xsuite-{args['XSUITE_VERSION']}"
    f"_tb-{args['TOOLBOX_VERSION']}-{target}-r{revision}"
)

tag_exists = subprocess.run(
	["docker", "manifest", "inspect", tag],
	stdout = subprocess.DEVNULL,
	stderr = subprocess.DEVNULL
).returncode == 0

print(f"The tag '{tag}' exists = {tag_exists}")

github_output = os.environ.get("GITHUB_OUTPUT")
if github_output:
	with open(github_output, "a") as f:
		f.write(f"tag={tag}\n")
		f.write(f"tag_exists={'true' if tag_exists else 'false'}\n")