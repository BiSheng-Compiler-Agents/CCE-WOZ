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
from dataclasses import dataclass

from smolagents import Tool

from smolagents.agent_types import (
    AgentText,
)


@dataclass
class ForwardResult:
    compile_status: bool
    run_status: bool
    compile_message: str = ""
    run_message: str = ""

    def __str__(self):
        return f"Compile Status: {'Success' if self.compile_status else f'Failure: {self.compile_message}'}, Run Status: {'Success' if self.run_status else f'Failure: {self.run_message}'}"

class CCECompileTool(Tool):
    name = "compile_cce"
    description = (
        "Compile a `.cce` file on a remote host using Huawei CCEC compiler. "
        "It uploads the file, runs the compiler, and downloads the `.o` result. "
    )

    inputs = {
        "cce_path": {
            "type": "string",
            "description": "Path to the local .cce source file"
        }
    }

    output_type = "string"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Load .env from pipeline/.env or fallback
        env_path = kwargs.get("env_path", None)
        assert env_path != None, "Env_path must be specified."
        env_path = os.path.realpath(env_path)
        if os.path.exists(env_path):
            load_dotenv(env_path)
        else:
            load_dotenv(find_dotenv(usecwd=True))

        required_keys = ["SSH_USERNAME", "SSH_HOSTIP", "SSH_PASSWORD"]
        missing_keys = [k for k in required_keys if os.environ.get(k) is None]
        if missing_keys:
            raise ValueError(f"Missing required environment variables: {missing_keys}")

        self.ssh_user = os.environ["SSH_USERNAME"]
        self.ssh_host = os.environ["SSH_HOSTIP"]
        self.ssh_password = os.environ["SSH_PASSWORD"]

        self.remote_workdir = os.environ.get("REMOTE_WORKDIR", "~/tmp_compile_dir")
        self.cann_env_path = os.environ.get("CANN_ENV_PATH", "~/cann_install/latest/bin/setenv.bash")
        self.host_executable = os.environ.get("HOST_EXECUTABLE", None)

    def forward(self, cce_path: str) -> AgentText:
        local_path = os.path.abspath(cce_path)
        forward_result = ForwardResult(compile_status=False, run_status=False)  # Start with initial status

        if not os.path.exists(local_path):
            forward_result.compile_message = f"❌ File does not exist: {local_path}"
            return str(forward_result)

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

        run_cmd = (
            f"source {self.cann_env_path} && "
            f"{self.host_executable if self.host_executable else '/'} {remote_o}"
        )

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
                forward_result.compile_message = f"❌ CCE compilation failed:\n{compile_stderr}"
                return str(forward_result)

            # Update compile status
            forward_result.compile_status = True
            forward_result.compile_message = "Compilation succeeded."

            # Run kernel's binary
            stdin, stdout, stderr = ssh.exec_command(run_cmd)
            run_stdout = stdout.read().decode()
            run_stderr = stderr.read().decode()

            # Check if the target string is in the last 'last_n_chars' characters of stdout
            last_n_chars = 1000
            if "Output does not match reference" in run_stdout[-last_n_chars:]:
                forward_result.run_message = f"❌ Output does not match reference\n{run_stdout}"
                return str(forward_result)

            # Update run status if there's no error
            if "Output matches reference." in run_stdout[-last_n_chars:]:
                forward_result.run_status = True
                forward_result.run_message = f"✅ Runtime Output saved to `{local_o}`"
            else:
                forward_result.run_status = False
                forward_result.run_message = f"❌ Output is invalid"

            # Download result
            with SCPClient(ssh.get_transport()) as scp:
                scp.get(remote_o, local_o)

            return str(forward_result)

        except Exception as e:
            forward_result.compile_message = "❌ Compilation failed or runtime error:"
            forward_result.run_message = str(e)
            return str(forward_result)
        finally:
            ssh.close()

    def _hash_file(self, path: str) -> str:
        """SHA256 hash of file contents"""
        sha256 = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(8192):
                sha256.update(chunk)
        return sha256.hexdigest()[:16]  # short hash
