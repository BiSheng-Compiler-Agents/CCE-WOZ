# ===- tools.py - Triton2CCE with Multi-step agent - Tools ---------------===//
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# ===----------------------------------------------------------------------------------------===//
import hashlib
import os
import difflib
import paramiko
from pathlib import Path

from scp import SCPClient
from dotenv import load_dotenv, find_dotenv

from smolagents import Tool
from rich.panel import Panel
from rich.syntax import Syntax

from smolagents.agent_types import (
    AgentText,
)

from translate_agent import console

class FileLoadTool(Tool):
    """
    A tool that load Triton kernel source code from a *.py file
    """
    name = "load_py_file"
    description = "A tool that opens a Python file and loads its content into a string. It takes a file path as input \
                    and returns the file as a string."
    inputs = {
        "file_path": {"type": "string", "description": "The path to the C file to be opened."}
    }
    output_type = "string"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, file_path: str):
        """
        Opens the python file at the given path and loads its content into a string

        Args:
            file_path (str): The path to the C file to be opened.

        Returns:
            str: The content of the C file as a string
        """
        # Convert the file path to a Path object
        file_path = Path(file_path)

        # Check if path exists
        if not file_path.exists():
            raise FileNotFoundError(
                f"The file at path '{file_path}' does not exist.")

        # Check if file exists
        if not file_path.is_file():
            raise ValueError(
                f"The path '{file_path}' does not point to a file.")

        with open(file_path, 'r', encoding='utf-8') as file:
            file_content = file.read()
        return (file_content, file_path)


class FileSaveTool(Tool):
    name = "save_cce_file"
    description = "Save the generated CCE file. The input is a string represents the generated program.\
    The output is the path to the local file."
    inputs = {
        "cce_program": {
            "type": "string",
            "description": "The CCE program."
        },
        "destination_path": {
            "type": "string",
            "description": "The path to the CCE program."
        },
    }
    output_type = "string"

    def __init__(self, compare=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.compare = compare

    def forward(self, cce_program: str, destination_path: str) -> str:
        # Check if the file already exists
        if os.path.exists(destination_path):
            # Read the existing content
            with open(destination_path, "r") as file:
                existing_content = file.read()
            if self.compare:
                # Compare the existing content with the new content
                if existing_content == cce_program:
                    console.print(Panel("Content is identical. No need to save.", title="Info", style="blue"))
                    return False  # No changes needed
                else:
                    # Show the diff between existing and new content
                    console.print(Panel("The file already exists and its content differs from the new content.", title="Warning", style="yellow"))
                    console.print(Panel("Differences:", title="Diff", style="green"))
                    
                    # Generate a unified diff
                    diff = difflib.unified_diff(
                        existing_content.splitlines(),
                        cce_program.splitlines(),
                        fromfile="Existing Content",
                        tofile="New Content",
                        lineterm="",
                    )
                    
                    # Print the diff with syntax highlighting
                    diff_text = "\n".join(diff)
                    console.print(Syntax(diff_text, "diff", theme="monokai", line_numbers=True))
                    
                    # Prompt the user before overwriting
                    user_input = input("Do you want to overwrite it? (yes/no): ").strip().lower()
                    if user_input != "yes":
                        console.print(Panel("Save operation canceled.", title="Info", style="blue"))
        try:
            with open(destination_path, 'w', encoding='utf-8') as file:
                file.write(cce_program)
        except FileNotFoundError:
            return f"Destination path: {destination_path} doesn't exist."
        return f"Program saved successfully at {destination_path}. ✅ Next step, PLEASE MAKE A TOOL CALL to `compile_cce` directly. to validate the syntax. DO NOT DO anything else." 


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

__all__ = [
    "FileLoadTool",
    "FileSaveTool",
    "CCECompileTool",
]
