# ===- tools.py - Triton2CCE with Multi-step agent - Tools ---------------===//
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# ===----------------------------------------------------------------------------------------===//
import hashlib
import os
import paramiko

from scp import SCPClient
from dotenv import load_dotenv, find_dotenv

from smolagents import Tool

from smolagents.agent_types import (
    AgentText,
)

class CCECompileTool(Tool):
    name = "compile_cce"
    description = (
        "Compile a `.cce` file on a remote host using Huawei CCEC compiler. "
        "It uploads the file, runs the compiler, and downloads the `.o` result. "
        "Set `dry_run=True` to simulate the process without actual execution."
    )

    inputs = {
        "cce_path": {
            "type": "string",
            "description": "Path to the local .cce source file"
        }
    }

    output_type = "string"

    def __init__(self, dry_run: bool = False, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Load .env from pipeline/.env or fallback
        env_path = kwargs.get("env_path", None)
        assert env_path != None, "Env_path must be specified."
        env_path = os.path.realpath(env_path)
        if os.path.exists(env_path):
            load_dotenv(env_path)
        else:
            load_dotenv(find_dotenv(usecwd=True))

        required_keys = ["SSH_USER", "SSH_HOST", "SSH_PASSWORD"]
        missing_keys = [k for k in required_keys if os.environ.get(k) is None]
        if missing_keys:
            raise ValueError(f"Missing required environment variables: {missing_keys}")

        self.ssh_user = os.environ["SSH_USER"]
        self.ssh_host = os.environ["SSH_HOST"]
        self.ssh_password = os.environ["SSH_PASSWORD"]

        self.remote_workdir = os.environ.get("REMOTE_WORKDIR", "~/tmp_compile_dir")
        self.cann_env_path = os.environ.get("CANN_ENV_PATH", "~/cann_install/latest/bin/setenv.bash")

        self.dry_run = dry_run

    def forward(self, cce_path: str) -> AgentText:
        local_path = os.path.abspath(cce_path)
        if not os.path.exists(local_path):
            return f"❌ File does not exist: {local_path}"

        # Use hash to generate unique remote filenames
        file_hash = self._hash_file(local_path)
        filename = os.path.basename(local_path)
        base, _ = os.path.splitext(filename)
        remote_cce = os.path.join(self.remote_workdir, f"{file_hash}_{filename}")
        remote_o = os.path.join(self.remote_workdir, f"{file_hash}_{base}.o")
        local_o = os.path.join(os.path.dirname(local_path), f"{base}.o")

        compile_cmd = (
            f"source {self.cann_env_path} && "
            f"cd {self.remote_workdir} && "
            f"ccec -c --cce-aicore-only -O2 -std=c++17 "
            f"--cce-aicore-arch=dav-m300 "
            f"-mllvm -cce-aicore-function-stack-size=16000 "
            f"-mllvm -cce-aicore-fp-ceiling=2 "
            f"-mllvm -cce-aicore-record-overflow=false "
            f"--cce-auto-sync -mllvm -api-deps-filter "
            f"{file_hash}_{filename} -o {file_hash}_{base}.o"
        )

        if self.dry_run:
            return f"📝 [Dry Run] Would run:\n```\n{compile_cmd}\n```'"

        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

        try:
            ssh.connect(
                hostname=self.ssh_host,
                username=self.ssh_user,
                password=self.ssh_password,
            )

            ssh.exec_command(f"mkdir -p {self.remote_workdir}")

            # Upload .cce file if hash-named version does not exist remotely
            stdin, stdout, stderr = ssh.exec_command(f"test -f {remote_cce} && echo EXISTS || echo MISSING")
            result = stdout.read().decode().strip()
            if result == "MISSING":
                with SCPClient(ssh.get_transport()) as scp:
                    scp.put(local_path, remote_cce)

            # Run compile command
            stdin, stdout, stderr = ssh.exec_command(compile_cmd)
            compile_stdout = stdout.read().decode()
            compile_stderr = stderr.read().decode()
            if compile_stderr.strip():
                return f"❌ CCE compilation failed:\n{compile_stderr}"

            # Download result
            with SCPClient(ssh.get_transport()) as scp:
                scp.get(remote_o, local_o)

            return f"✅ Compilation succeeded. Output saved to `{local_o}`"

        except Exception as e:
            return f"❌ Compilation failed: {str(e)}"
        finally:
            ssh.close()

    def _hash_file(self, path: str) -> str:
        """SHA256 hash of file contents"""
        sha256 = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(8192):
                sha256.update(chunk)
        return sha256.hexdigest()[:16]  # short hash
